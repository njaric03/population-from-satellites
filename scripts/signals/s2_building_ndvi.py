import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import config
from scripts.signals.common import KEY

# R5: per-building Sentinel-2 L2A NDVI at 10 m. Hypothesis: abandoned houses have
# overgrown roofs and yards, so summer NDVI on and around each mapped building (and its
# change since 2018) separates depopulating from stable settlements of the same size.
# extract <year>: per MGRS square, download B04, B08, SCL of the selected scenes, NDVI at
#   10 m (SCL classes 4, 5, 7 kept, SCL upsampled by nearest), exactextract coverage
#   weighted sum and count per footprint ("roof") and per 20 m buffer including the
#   footprint; the yard is the exact ring buffer minus footprint, from those sums.
#   One parquet per scene, rasters deleted after each scene.
# features <year>: best scene per building, settlement aggregates.
# evaluate: reference protocol, noise control, Spearman and bootstrap tests.

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIX = "sentinel-s2-l2a-cogs/34/T"
OUT = config.SIGNALS3_OUT
RAST = config.SIGNALS_RAST / "s2b"
BUILDINGS_UTM = RAST / "buildings_utm.parquet"   # bid, id, key, area_m2, cx, cy, wkb (EPSG:32634)
TILES_2022 = config.SIGNALS_OUT / "s2_tiles.csv"
SCL_OK = [4, 5, 7]
BUFFER_M = 20.0
MIN_ROOF_VALID = 0.5     # share of the footprint covered by valid NDVI pixels
MIN_BUILDINGS = 3        # settlement features need this many valid buildings
TIE_TOL = 1e-6
N_PROC = 4
PREFETCH = 2
CHUNK = 50_000
MAX_CLOUD = 10.0
SCENES_PER_TILE = 2
SEASON = {2022: ("20220615", "20220831"), 2018: ("20180615", "20180831")}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def http_get(url: str) -> bytes:
    return subprocess.run(["curl", "-sS", "-f", "--retry", "3", url], check=True,
                          capture_output=True).stdout


def item_meta(prefix: str, scene: str) -> dict:
    d = json.loads(http_get(f"{BUCKET}/{prefix}{scene}.json"))
    p, a = d["properties"], d["assets"]
    rb = a["red"].get("raster:bands", [{}])[0]
    return {"cloud": p.get("eo:cloud_cover"), "nodata": p.get("s2:nodata_pixel_percentage"),
            "baseline": p.get("s2:processing_baseline"), "scale": rb.get("scale", 1e-4),
            "offset": rb.get("offset", 0.0), "bbox": d["bbox"]}


def select_scenes(year: int, squares: list[str]) -> pd.DataFrame:
    # 2022: the scenes of s2_tiles.csv. Other years: the same rule as s2_ndvi.py
    # (cloud <= 10%, rank by nodata% + cloud%, best 2 per square, 15 Jun to 31 Aug).
    path = OUT / f"scenes_{year}.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    if year == 2022:
        t = pd.read_csv(TILES_2022)
        for r in t.itertuples():
            rows.append({"square": r.square, "scene": r.scene, "date": r.date,
                         "prefix": r.prefix, "rank": r.rank,
                         **{k: v for k, v in item_meta(r.prefix, r.scene).items() if k != "bbox"}})
    else:
        import re
        d0, d1 = SEASON[year]
        for sq in squares:
            items = []
            for m in (6, 7, 8):
                xml = http_get(f"{BUCKET}/?list-type=2&prefix={PREFIX}/{sq}/{year}/{m}/"
                               f"&delimiter=/").decode()
                for p in re.findall(r"<Prefix>([^<]+)</Prefix>", xml)[1:]:
                    sid = p.rstrip("/").split("/")[-1]
                    date = sid.split("_")[2]
                    if d0 <= date <= d1:
                        md = item_meta(p, sid)
                        items.append({"square": sq, "scene": sid, "date": date, "prefix": p,
                                      **{k: v for k, v in md.items() if k != "bbox"}})
            # 2018 has reprocessed duplicates (_0_L2A, _1_L2A) of one acquisition: keep the
            # latest sequence per date, so two picks are two different dates
            items.sort(key=lambda i: (i["date"], i["scene"].split("_")[3]))
            items = list({i["date"]: i for i in items}.values())
            ok = [i for i in items if i["cloud"] is not None and i["cloud"] <= MAX_CLOUD]
            ok.sort(key=lambda i: (i["nodata"] or 0) + i["cloud"])
            log(f"{sq} {year}: {len(items)} scenes in season, {len(ok)} with cloud <= {MAX_CLOUD}%")
            for rank, i in enumerate(ok[:SCENES_PER_TILE]):
                rows.append({**i, "rank": rank})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def _curl(url: str, f: Path) -> None:
    if f.exists():
        return
    # retried from scratch after a reset (the proxy can cut long transfers; a resumed
    # file once came out corrupt with the right length)
    part = f.with_suffix(".tif.part")
    for attempt in range(6):
        part.unlink(missing_ok=True)
        r = subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "5", "--max-time", "1800",
                            "-o", str(part), url])
        if r.returncode == 0:
            part.rename(f)
            return
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed after retries: {url}")


def download_scene(row, dest: Path) -> Path:
    # the three bands in parallel
    dest.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda band: _curl(f"{BUCKET}/{row.prefix}{band}.tif", dest / f"{band}.tif"),
                    ("B04", "B08", "SCL")))
    return dest


_NDVI = None   # set before forking workers
_BOUNDS = None
_WKT = None


def _extract_chunk(args):
    import geopandas as gpd
    import shapely
    from exactextract import exact_extract
    from exactextract.raster import NumPyRasterSource
    bids, wkb = args
    src = NumPyRasterSource(_NDVI, *_BOUNDS, nodata=np.nan, srs_wkt=_WKT)
    g = shapely.from_wkb(wkb)
    out = {"bid": bids}
    for name, geo in (("roof", g), ("buf", shapely.buffer(g, BUFFER_M, quad_segs=4))):
        gdf = gpd.GeoDataFrame({"k": np.arange(len(bids))}, geometry=geo, crs=_WKT)
        r = exact_extract(src, gdf, ["sum", "count"], include_cols=["k"], output="pandas")
        r = r.set_index("k").reindex(np.arange(len(bids)))
        out[f"{name}_sum"] = r["sum"].to_numpy("float64")
        out[f"{name}_cnt"] = r["count"].to_numpy("float64")
    return pd.DataFrame(out)


def scene_ndvi(d: Path, scale: float, offset: float):
    import rasterio
    with rasterio.open(d / "B04.tif") as r:
        red = r.read(1)
        b, crs = r.bounds, r.crs
    with rasterio.open(d / "B08.tif") as r:
        nir = r.read(1)
    with rasterio.open(d / "SCL.tif") as r:
        scl = r.read(1, out_shape=red.shape)   # nearest upsampling 20 m to 10 m
    ok = np.isin(scl, SCL_OK) & (red > 0) & (nir > 0)
    del scl
    rr = red.astype("float32") * scale + offset
    del red
    nn = nir.astype("float32") * scale + offset
    del nir
    ok &= (rr > 0) & (nn > 0)
    ndvi = np.full(rr.shape, np.nan, dtype="float32")
    ndvi[ok] = (nn[ok] - rr[ok]) / (nn[ok] + rr[ok])
    return ndvi, (b.left, b.bottom, b.right, b.top), crs.to_wkt(), float(ok.mean())


def extract(year: int) -> None:
    global _NDVI, _BOUNDS, _WKT
    OUT.mkdir(parents=True, exist_ok=True)
    per_scene = OUT / f"per_scene_{year}"
    per_scene.mkdir(exist_ok=True)
    b = pd.read_parquet(BUILDINGS_UTM, columns=["bid", KEY, "cx", "cy"])
    sq22 = pd.read_csv(TILES_2022)
    scenes = select_scenes(year, sorted(sq22.square.unique()))
    # square bounds from the SCL header of the first scene; squares ordered by the number
    # of settlements with building centroids inside (largest first)
    sq_bounds = {}
    for sq in scenes.square.unique():
        r = scenes[scenes.square == sq].iloc[0]
        import rasterio
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(f"/vsicurl/{BUCKET}/{r.prefix}SCL.tif") as s:
                sq_bounds[sq] = tuple(s.bounds)
    def inside(bb):
        return ((b.cx > bb[0]) & (b.cx < bb[2]) & (b.cy > bb[1]) & (b.cy < bb[3])).to_numpy()
    n_set = {sq: b.loc[inside(bb), KEY].nunique() for sq, bb in sq_bounds.items()}
    order = sorted(n_set, key=lambda s: -n_set[s])
    log("square order (settlements with building centroids inside):",
        [(s, n_set[s]) for s in order])
    todo = [r for sq in order for r in scenes[scenes.square == sq].itertuples()
            if not (per_scene / f"{r.scene}.parquet").exists()]
    log(f"{year}: {len(scenes)} scenes, {len(todo)} to process")
    wkb = pd.read_parquet(BUILDINGS_UTM, columns=["wkb"]).wkb.to_numpy()
    # downloads run up to PREFETCH scenes ahead of the extraction
    pool_ex = ThreadPoolExecutor(PREFETCH)
    futs = {j: pool_ex.submit(download_scene, todo[j], RAST / todo[j].scene)
            for j in range(min(PREFETCH, len(todo)))}
    stats = []
    for i, row in enumerate(todo):
        t0 = time.time()
        try:
            d = futs.pop(i).result()
        except Exception as e:
            log(f"FAILED download {row.scene}: {e}")
            d = None
        if i + PREFETCH < len(todo):
            nxt = todo[i + PREFETCH]
            futs[i + PREFETCH] = pool_ex.submit(download_scene, nxt, RAST / nxt.scene)
        if d is None:
            continue
        t_dl = time.time() - t0
        mb = sum(f.stat().st_size for f in d.glob("*.tif")) / 1e6
        # the item metadata gives offset -0.1 for baseline 04.00, but the DN of these COGs
        # are already harmonized (red over vegetation ~200-400 DN, 1st percentile ~205;
        # with an embedded +1000 they would be >= 1000), so no offset is applied
        _NDVI, _BOUNDS, _WKT, valid = scene_ndvi(d, row.scale, 0.0)
        m = inside(_BOUNDS)
        bids = b.bid.to_numpy()[m]
        chunks = [(bids[j:j + CHUNK], wkb[bids[j:j + CHUNK]]) for j in range(0, len(bids), CHUNK)]
        with get_context("fork").Pool(N_PROC) as pool:
            res = pd.concat(pool.map(_extract_chunk, chunks), ignore_index=True)
        for c in res.columns[1:]:
            res[c] = res[c].astype("float32")
        res.to_parquet(per_scene / f"{row.scene}.parquet", index=False)
        _NDVI = None
        shutil.rmtree(d)
        st = {"scene": row.scene, "square": row.square, "mb": round(mb, 1),
              "valid_pixel_share": round(valid, 4), "buildings": int(m.sum()),
              "roof_valid": int((res.roof_cnt > 0).sum()), "wait_s": round(t_dl),
              "total_s": round(time.time() - t0)}
        stats.append(st)
        log(st, "| free GB", round(shutil.disk_usage(RAST).free / 1e9, 1))
        sp = OUT / f"extract_stats_{year}.csv"
        pd.DataFrame([st]).to_csv(sp, mode="a", header=not sp.exists(), index=False)
    pool_ex.shutdown()


def best_scene(year: int) -> pd.DataFrame:
    # Per building: scenes with the maximal roof valid coverage (ties within TIE_TOL are
    # averaged); roof and yard NDVI from those scenes.
    b = pd.read_parquet(BUILDINGS_UTM, columns=["bid", KEY, "area_m2"])
    parts = []
    for p in sorted((OUT / f"per_scene_{year}").glob("*.parquet")):
        r = pd.read_parquet(p)
        r["scene"] = p.stem
        parts.append(r)
    s = pd.concat(parts, ignore_index=True)
    s = s.merge(b[["bid", "area_m2"]], on="bid", how="left")
    s["roof_cov"] = (s.roof_cnt / (s.area_m2 / 100.0)).clip(upper=1.0)
    s["roof"] = s.roof_sum / s.roof_cnt
    ring_cnt = s.buf_cnt - s.roof_cnt
    s["yard"] = np.where(ring_cnt > 0.5, (s.buf_sum - s.roof_sum) / ring_cnt, np.nan)
    s = s[s.roof_cnt > 0]
    mx = s.groupby("bid").roof_cov.transform("max")
    s = s[s.roof_cov >= mx - TIE_TOL]
    g = s.groupby("bid")
    pb = pd.DataFrame({"roof": g.roof.mean(), "yard": g.yard.mean(), "roof_cov": g.roof_cov.max(),
                       "n_scenes": g.size()})
    pb = b.set_index("bid").join(pb, how="left")
    return pb


def settlement_features(pb: pd.DataFrame, tag: str) -> pd.DataFrame:
    d = pb[pb.roof_cov >= MIN_ROOF_VALID].copy()
    d["w"] = d.area_m2
    d["gt04"] = (d.roof > 0.4).astype(float)
    d["gt06"] = (d.roof > 0.6).astype(float)
    d["diff"] = d.roof - d.yard
    g = d.groupby(KEY)
    sw = g.w.sum()
    f = pd.DataFrame({
        f"{tag}_roof_mean": g.roof.mean(),
        f"{tag}_roof_median": g.roof.median(),
        f"{tag}_share_roof_gt04": g.gt04.mean(),
        f"{tag}_share_roof_gt06": g.gt06.mean(),
        f"{tag}_areaw_share_roof_gt04": (d.gt04 * d.w).groupby(d[KEY]).sum() / sw,
        f"{tag}_areaw_share_roof_gt06": (d.gt06 * d.w).groupby(d[KEY]).sum() / sw,
        f"{tag}_yard_mean": g.yard.mean(),
        f"{tag}_roof_minus_yard": g["diff"].mean(),
        f"{tag}_roof_std": g.roof.std(),
    })
    f[f"{tag}_n_valid"] = g.size()
    f = f.reindex(pd.Index(pb[KEY].unique(), name=KEY))
    f[f"{tag}_n_valid"] = f[f"{tag}_n_valid"].fillna(0)
    f[f"{tag}_n_buildings"] = pb.groupby(KEY).size()
    few = f[f"{tag}_n_valid"] < MIN_BUILDINGS
    f.loc[few, [c for c in f.columns if not c.endswith(("_n_valid", "_n_buildings"))]] = np.nan
    return f


def features(year: int) -> None:
    pb = best_scene(year)
    log(f"{year}: buildings {len(pb)} | with any valid roof pixel {int(pb.roof.notna().sum())}"
        f" | roof valid coverage >= {MIN_ROOF_VALID}: {int((pb.roof_cov >= MIN_ROOF_VALID).sum())}"
        f" | with yard: {int(pb.yard.notna().sum())} | scenes averaged (ties): "
        f"{pb.n_scenes.value_counts().to_dict()}")
    pb.reset_index().to_parquet(RAST / f"per_building_{year}.parquet", index=False)
    f = settlement_features(pb, f"s2b{year % 100}")
    f.reset_index().to_csv(OUT / f"s2_building_ndvi_{year}_features.csv", index=False,
                           float_format="%.6g")
    log(f"settlements with buildings {len(f)} | with features "
        f"{int(f.iloc[:, 0].notna().sum())}")
    print(f.describe().T.to_string(float_format=lambda x: f"{x:.3g}"))


FEATS = ["roof_mean", "roof_median", "share_roof_gt04", "share_roof_gt06",
         "areaw_share_roof_gt04", "areaw_share_roof_gt06", "yard_mean", "roof_minus_yard",
         "roof_std"]
CHANGE_FEATS = ["roof_mean", "yard_mean", "share_roof_gt04", "share_roof_gt06",
                "areaw_share_roof_gt04", "areaw_share_roof_gt06"]
G22 = [f"s2b22_{c}" for c in FEATS]
GCH = [f"s2bch_{c}" for c in CHANGE_FEATS]
TARGETS = ["share_unoccupied", "change_2002_2011", "change_2011_2022",
           "gbm_footprints_log_residual"]
N_BOOT = 2000


def change() -> None:
    a = pd.read_csv(OUT / "s2_building_ndvi_2022_features.csv").set_index(KEY)
    b = pd.read_csv(OUT / "s2_building_ndvi_2018_features.csv").set_index(KEY)
    f = pd.DataFrame(index=a.index)
    for c in CHANGE_FEATS:
        f[f"s2bch_{c}"] = a[f"s2b22_{c}"] - b.reindex(a.index)[f"s2b18_{c}"]
    f.reset_index().to_csv(OUT / "s2_building_ndvi_change_features.csv", index=False,
                           float_format="%.6g")
    log("change features: settlements with values", int(f.iloc[:, 0].notna().sum()))


def residualize(d: pd.DataFrame, cols: list[str], ctrl: list[str]) -> pd.DataFrame:
    # OLS residual of each feature on the controls (+ constant), rows with NaN stay NaN
    r = pd.DataFrame(index=d.index)
    for c in cols:
        ok = d[[c] + ctrl].notna().all(axis=1) & np.isfinite(d[c])
        X = np.column_stack([np.ones(ok.sum())] + [d.loc[ok, k].to_numpy(float) for k in ctrl])
        y = d.loc[ok, c].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r[c] = np.nan
        r.loc[ok, c] = y - X @ beta
    return r


def evaluate() -> None:
    from scipy.stats import spearmanr
    from scripts.analysis import depopulation_bias as db
    from scripts.signals import evaluate as ev
    from scripts.signals.size_confound import (DEP_CUT, SIZE_LABELS, SIZE_EDGES, STABLE_CUT,
                                               load, run_oof)
    pd.set_option("display.width", 250)
    t, dep = load()
    obs = pd.read_csv(config.SIGNALS2_OUT / "ghsl_observed_2018_features.csv")
    OBS = [c for c in obs.columns if c != KEY]
    t = t.merge(obs, on=KEY, how="left", validate="one_to_one")
    f22 = pd.read_csv(OUT / "s2_building_ndvi_2022_features.csv")
    t = t.merge(f22, on=KEY, how="left", validate="one_to_one")
    has_ch = (OUT / "s2_building_ndvi_change_features.csv").exists()
    feats = list(G22)
    if has_ch:
        t = t.merge(pd.read_csv(OUT / "s2_building_ndvi_change_features.csv"), on=KEY,
                    how="left", validate="one_to_one")
        feats += GCH
    el = pd.read_csv(OUT / "settlement_elev_latlon.csv").rename(
        columns={"lat": "ctrl_lat", "lon": "ctrl_lon", "elev_mean": "ctrl_elev"})
    t = t.merge(el, on=KEY, how="left", validate="one_to_one")
    log(f"model table {len(t)} | dep subset {int(dep.sum())} | with s2b22 features "
        f"{int(t[G22[0]].notna().sum())}" + (f" | with change {int(t[GCH[0]].notna().sum())}"
                                              if has_ch else ""))
    for c in feats:
        print(f"  {c:34s} non-missing {int(t[c].notna().sum())}")

    k = len(G22) + (len(GCH) if has_ch else 0)
    noise = [f"noise_{i:02d}" for i in range(k)]
    A = db.ATRIBUTI
    specs = [("gbm_footprints", A),
             ("gbm_footprints_s2_building_ndvi", A + G22),
             (f"noise_{len(G22)}", A + noise[:len(G22)]),
             ("gbm_footprints_ghsl_observed_2018", A + OBS),
             ("gbm_footprints_ghsl_observed_2018_s2_building_ndvi", A + OBS + G22),
             (f"ghsl_observed_2018_noise_{len(G22)}", A + OBS + noise[:len(G22)])]
    if has_ch:
        specs += [("gbm_footprints_s2_building_ndvi_change", A + GCH),
                  (f"noise_{len(GCH)}", A + noise[:len(GCH)]),
                  ("gbm_footprints_s2_building_ndvi_2022_and_change", A + G22 + GCH),
                  (f"noise_{k}", A + noise),
                  ("gbm_footprints_ghsl_observed_2018_s2_building_ndvi_change", A + OBS + GCH),
                  ("gbm_footprints_ghsl_observed_2018_s2_building_ndvi_2022_and_change",
                   A + OBS + G22 + GCH),
                  (f"ghsl_observed_2018_noise_{k}", A + OBS + noise)]

    def make(name, tt, inputs, folds, seed):
        ev.add_noise(tt, k, seed)      # same noise draw per seed for all models
        return db.oof_predict(tt, inputs, folds, seed)

    oof, rows = run_oof(t, dep, specs, make=make)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "s2_building_ndvi_rows_per_seed.csv", index=False, float_format="%.5f")
    tidy = db.summarize(per_seed.drop(columns="seed").to_dict("records"))
    tidy.to_csv(OUT / "s2_building_ndvi_tidy.csv", index=False, float_format="%.4f")

    # compact summary table
    summ = []
    for name, _ in specs:
        for protocol in db.PROTOKOLI:
            s = tidy[(tidy.estimator == name) & (tidy.protocol == protocol)]

            def v(an, b, st, col="mean"):
                x = s[(s.analysis == an) & (s.subset == "all") & (s.bin == b) & (s.stat == st)]
                return float(x[col].iloc[0]) if len(x) else np.nan
            met = s[s.analysis == "metrics"].set_index("stat")
            r = {"estimator": name, "protocol": protocol,
                 "r2log_mean": met.loc["oof_r2_log", "mean"],
                 "r2log_std": met.loc["oof_r2_log", "std"],
                 "medape_mean": met.loc["oof_medape", "mean"],
                 "medape_std": met.loc["oof_medape", "std"]}
            for tag, an in (("0211", "ratio_by_change_2002_2011"),
                            ("1122", "ratio_by_change_2011_2022")):
                r[f"worst_{tag}_median_ratio"] = v(an, "< -40%", "median_ratio")
                r[f"worst_{tag}_median_ratio_std"] = v(an, "< -40%", "median_ratio", "std")
                r[f"worst_{tag}_share_over_1.5"] = v(an, "< -40%", "share_over_1.5")
            summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "s2_building_ndvi_summary.csv", index=False, float_format="%.4f")
    print("\nsummary (5 seeds; worst bin = '< -40%'):")
    print(summ.to_string(float_format=lambda x: f"{x:.3f}"))
    nbin = tidy[(tidy.analysis.str.startswith("ratio_by")) & (tidy.subset == "all")
                & (tidy.bin == "< -40%")].drop_duplicates("analysis")[["analysis", "n"]]
    print(nbin.to_string())

    # Spearman, raw and residualized on lat, lon, elevation; dep subset
    resid_src = pd.read_csv(config.SIGNALS2_OUT / "r1_oof_seed_mean.csv")[[KEY, "gbm_footprints__opstina"]]
    t = t.merge(resid_src, on=KEY, how="left", validate="one_to_one")
    t["gbm_footprints_log_residual"] = np.log1p(t.gbm_footprints__opstina) - t.ylog
    d = t[dep].copy()
    d["size_class"] = pd.cut(d.pop_2011, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    ctrl = ["ctrl_lat", "ctrl_lon", "ctrl_elev"]
    rz = residualize(d, feats, ctrl)
    rows = []
    for version, src in (("raw", d[feats]), ("resid_lat_lon_elev", rz)):
        for c in feats:
            for tgt in TARGETS:
                for sc in ["all"] + SIZE_LABELS:
                    m = np.ones(len(d), bool) if sc == "all" else (d.size_class == sc).to_numpy()
                    x, y = src[c].to_numpy()[m], d[tgt].to_numpy()[m]
                    ok = np.isfinite(x) & np.isfinite(y)
                    rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 else np.nan
                    rows.append({"version": version, "feature": c, "target": tgt,
                                 "size_class": sc, "n": int(ok.sum()), "spearman_rho": rho})
    sp = pd.DataFrame(rows)
    sp.to_csv(OUT / "s2_building_ndvi_spearman.csv", index=False, float_format="%.4f")
    for version in ("raw", "resid_lat_lon_elev"):
        x = sp[(sp.version == version)]
        print(f"\nSpearman ({version}), all dep settlements:")
        print(x[x.size_class == "all"].pivot(index="feature", columns="target", values="spearman_rho")
              .reindex(feats).to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"\nSpearman ({version}) with change_2002_2011 by pop_2011 class:")
        print(x[(x.target == "change_2002_2011")].pivot(index="feature", columns="size_class",
              values="spearman_rho").reindex(index=feats, columns=["all"] + SIZE_LABELS)
              .to_string(float_format=lambda v: f"{v:.3f}"))
    print("n per size class:", d.size_class.value_counts().reindex(SIZE_LABELS).to_dict())

    # 3 strongest features: largest mean |rho| with change_2002_2011 over the six size
    # classes (raw); bootstrap of median(depop) - median(stable) in the first 3 classes
    w = sp[(sp.version == "raw") & (sp.target == "change_2002_2011") & (sp.size_class != "all")]
    top = (w.assign(a=w.spearman_rho.abs()).groupby("feature").a.mean()
           .sort_values(ascending=False).index[:3].tolist())
    log("3 strongest features (mean |rho| within size classes, raw):", top)
    rng = np.random.default_rng(0)
    brows = []
    for version, src in (("raw", d[feats]), ("resid_lat_lon_elev", rz)):
        for c in top:
            for sc in SIZE_LABELS[:3]:
                m = (d.size_class == sc).to_numpy()
                ch = d.change_2002_2011.to_numpy()
                x = src[c].to_numpy()
                a = x[m & (ch < DEP_CUT) & np.isfinite(x)]
                b = x[m & (ch > STABLE_CUT) & np.isfinite(x)]
                r = {"version": version, "feature": c, "size_class": sc, "n_depop": len(a),
                     "n_stable": len(b)}
                if len(a) >= 5 and len(b) >= 5:
                    boot = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))
                            for _ in range(N_BOOT)]
                    r |= {"median_depop": np.median(a), "median_stable": np.median(b),
                          "diff": np.median(a) - np.median(b),
                          "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)}
                brows.append(r)
    bt = pd.DataFrame(brows)
    bt.to_csv(OUT / "s2_building_ndvi_bootstrap.csv", index=False, float_format="%.4f")
    print("\nbootstrap depop (change_2002_2011 < -30%) minus stable (> -10%):")
    print(bt.to_string(float_format=lambda v: f"{v:.4f}"))


def dncheck(year: int) -> None:
    # Offset check per scene at the 1/8 overview: red and NIR DN percentiles over SCL
    # vegetation (class 4). Harmonized DN have red p1 well below 1000; an embedded +1000
    # offset would put it above 1000. The extraction applies no offset, so any scene with
    # red p1 >= 900 is flagged.
    import rasterio
    sc = pd.read_csv(OUT / f"scenes_{year}.csv")
    rows = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for r in sc.itertuples():
            a = {}
            for band in ("SCL", "B04", "B08"):
                with rasterio.open(f"/vsicurl/{BUCKET}/{r.prefix}{band}.tif") as src:
                    a[band] = src.read(1, out_shape=(1372, 1372))
            v = (a["SCL"] == 4) & (a["B04"] > 0)
            rows.append({"scene": r.scene, "baseline": r.baseline, "meta_offset": r.offset,
                         "veg_px": int(v.sum()),
                         "red_p1": np.percentile(a["B04"][v], 1) if v.any() else np.nan,
                         "red_p50": np.percentile(a["B04"][v], 50) if v.any() else np.nan,
                         "nir_p50": np.percentile(a["B08"][v], 50) if v.any() else np.nan})
    d = pd.DataFrame(rows)
    d["flag_offset_embedded"] = d.red_p1 >= 900
    d.to_csv(OUT / f"scenes_{year}_dncheck.csv", index=False)
    print(d.to_string())


DEM_DIR = config.SIGNALS_RAST / "dem"
DEM_URL = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{t}_DEM/"
           "Copernicus_DSM_COG_30_{t}_DEM.tif")


def dem() -> None:
    # Copernicus GLO-90 mean elevation per settlement (control for the residualized Spearman)
    import rasterio
    from rasterio.merge import merge
    from scripts.signals.common import download, load_settlements, zonal
    nas = load_settlements()
    x0, y0, x1, y1 = nas.to_crs(4326).total_bounds
    tifs = []
    for lat in range(int(np.floor(y0)), int(np.floor(y1)) + 1):
        for lon in range(int(np.floor(x0)), int(np.floor(x1)) + 1):
            t = f"N{lat:02d}_00_E{lon:03d}_00"
            try:
                tifs.append(str(download(DEM_URL.format(t=t), DEM_DIR / f"{t}.tif")))
            except subprocess.CalledProcessError as e:
                log("DEM tile missing", t, e)
    mos, tr = merge(tifs)
    with rasterio.open(tifs[0]) as r:
        prof = r.profile | {"height": mos.shape[1], "width": mos.shape[2], "transform": tr,
                            "tiled": True, "compress": "deflate"}
    mosaic = DEM_DIR / "dem_mosaic.tif"
    with rasterio.open(mosaic, "w", **prof) as dst:
        dst.write(mos)
    z = zonal(mosaic, nas, ["mean"]).rename(columns={"mean": "elev_mean"})
    c = nas.to_crs(4326).geometry.representative_point()
    z = z.join(pd.DataFrame({"lon": c.x.values, "lat": c.y.values}, index=nas[KEY].values))
    OUT.mkdir(parents=True, exist_ok=True)
    z.reset_index().rename(columns={"index": KEY}).to_csv(OUT / "settlement_elev_latlon.csv",
                                                          index=False, float_format="%.6g")
    log(f"DEM tiles {len(tifs)} | settlements with elevation {int(z.elev_mean.notna().sum())}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1]
    if cmd == "extract":
        extract(int(sys.argv[2]))
    elif cmd == "features":
        features(int(sys.argv[2]))
    elif cmd == "dem":
        dem()
    elif cmd == "dncheck":
        dncheck(int(sys.argv[2]))
    elif cmd == "change":
        change()
    elif cmd == "evaluate":
        evaluate()
    else:
        raise SystemExit(f"unknown command {cmd}")
