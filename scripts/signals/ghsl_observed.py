import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals import evaluate as ev
from scripts.signals.common import KEY, download, load_settlements, unzip_tif
from scripts.signals.size_confound import load, run_oof

# R3: GHSL built-up from observed products only (no 2020 epoch, which is extrapolated
# from observations up to 2018). Sentinel-2 2017-2018 composite derived 10 m layers:
#   GHS_BUILT_S_E2018 10 m    BUFRAC, 0-100 % of the 100 m2 cell built, 255 nodata
#   GHS_BUILT_S_NRES_E2018 10 m   1 = non-residential built
#   GHS_BUILT_C_MSZ_E2018 10 m    morphological settlement zone classes 1-25
#   GHS_BUILT_H AGBH / ANBH 2018 100 m (already downloaded for round 1)
# Per settlement, windowed reads (cell centre in polygon), sums are additive across tiles.

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
PRODUCTS = {
    "bufrac": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2018_GLOBE_R2023A_54009_10"),
    "nres": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E2018_GLOBE_R2023A_54009_10"),
    "msz": ("GHS_BUILT_C_GLOBE_R2023A", "GHS_BUILT_C_MSZ_E2018_GLOBE_R2023A_54009_10"),
}
RAST_DIR = config.SIGNALS_RAST / "ghsl10"
H100 = {"agbh": config.SIGNALS_RAST / "ghsl" / "GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C20.tif",
        "anbh": config.SIGNALS_RAST / "ghsl" / "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R4_C20.tif"}
OUT = config.SIGNALS2_OUT
RAW_CSV = OUT / "r3_ghsl_observed_raw.csv"
FEAT_CSV = OUT / "ghsl_observed_2018_features.csv"
EPS = 1.0
MSZ_CLASSES = [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25]


def list_tiles(product: str, layer: str) -> list[str]:
    url = f"{BASE}/{product}/{layer}/V1-0/tiles/"
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    return sorted(set(re.findall(rf"{layer}_V1_0_(R\d+_C\d+)\.zip", r.text)))


def tile_url(product: str, layer: str, tile: str) -> str:
    return f"{BASE}/{product}/{layer}/V1-0/tiles/{layer}_V1_0_{tile}.zip"


def fetch(tiles: list[str], keys=("bufrac", "nres", "msz")) -> dict[str, list[Path]]:
    out = {}
    for k in keys:
        product, layer = PRODUCTS[k]
        out[k] = []
        for tile in tiles:
            z = RAST_DIR / f"{layer}_V1_0_{tile}.zip"
            tif = RAST_DIR / f"{layer}_V1_0_{tile}.tif"
            t0 = time.time()
            if not (tif.exists() and tif.stat().st_size > 0):
                download(tile_url(product, layer, tile), z, timeout_s=3600)
                tif = unzip_tif(z, RAST_DIR)
                z.unlink()   # keep only the tif
            with rasterio.open(tif) as r:
                print(f"{k} {tile}: {r.dtypes[0]} nodata {r.nodata} {r.shape} {r.res} "
                      f"{r.bounds} ({time.time() - t0:.0f} s)", flush=True)
            out[k].append(tif)
    return out


def zonal_one(src, geom) -> np.ndarray | None:
    # Window over the polygon bounds clipped to the raster; returns values with the cell
    # centre inside the polygon, or None if no overlap.
    b = src.bounds
    x0, y0, x1, y1 = geom.bounds
    x0, y0, x1, y1 = max(x0, b.left), max(y0, b.bottom), min(x1, b.right), min(y1, b.top)
    if x0 >= x1 or y0 >= y1:
        return None
    w = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
    if w.width == 0 or w.height == 0:
        return None
    a = src.read(1, window=w)
    m = geometry_mask([geom], out_shape=a.shape, transform=src.window_transform(w), invert=True)
    return a[m]


def raw_stats(tifs: dict[str, list[Path]]) -> pd.DataFrame:
    nas = load_settlements()
    rows = {}
    for k in ("bufrac", "nres", "msz"):
        for tif in tifs.get(k, []):
            with rasterio.open(tif) as src:
                geoms = nas.to_crs(src.crs).geometry.values
                nd = src.nodata
                for key, g in zip(nas[KEY].values, geoms):
                    v = zonal_one(src, g)
                    if v is None or v.size == 0:
                        continue
                    r = rows.setdefault(key, {})
                    valid = v != nd if nd is not None else np.ones(v.size, bool)
                    r[f"{k}_n_valid"] = r.get(f"{k}_n_valid", 0) + int(valid.sum())
                    r[f"{k}_n_cells"] = r.get(f"{k}_n_cells", 0) + int(v.size)
                    vv = v[valid].astype("int64")
                    if k == "bufrac":
                        r["s_m2"] = r.get("s_m2", 0) + int(vv.sum())          # % of 100 m2 = m2
                        r["n_built"] = r.get("n_built", 0) + int((vv > 0).sum())
                        r["n_built50"] = r.get("n_built50", 0) + int((vv >= 50).sum())
                    elif k == "nres":
                        r["n_nres"] = r.get("n_nres", 0) + int((vv == 1).sum())
                    else:
                        cnt = np.bincount(vv, minlength=26)
                        for c in MSZ_CLASSES:
                            r[f"msz_{c}"] = r.get(f"msz_{c}", 0) + int(cnt[c])
            print(f"zonal {k} {tif.name}: {len(rows)} settlements so far", flush=True)
    for h, tif in H100.items():
        with rasterio.open(tif) as src:
            geoms = nas.to_crs(src.crs).geometry.values
            for key, g in zip(nas[KEY].values, geoms):
                v = zonal_one(src, g)
                if v is None:
                    continue
                v = v[(v != src.nodata) & (v > 0)] if src.nodata is not None else v[v > 0]
                r = rows.setdefault(key, {})
                r[f"h_{h}_mean_nonzero"] = float(v.mean()) if v.size else 0.0
    raw = pd.DataFrame.from_dict(rows, orient="index")
    raw.index.name = KEY
    return raw.reindex(nas[KEY].values)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    fp = pd.read_parquet(config.NASELJE_FOOTPRINTS).set_index(KEY)
    roof = fp.reindex(raw.index)["roof_area_m2"].astype("float64")
    f = pd.DataFrame(index=raw.index)
    n = raw.bufrac_n_valid
    msz_all = raw[[f"msz_{c}" for c in MSZ_CLASSES]].sum(axis=1)
    built_sp = raw[[f"msz_{c}" for c in MSZ_CLASSES if c >= 11]].sum(axis=1)
    open_sp = raw[[f"msz_{c}" for c in MSZ_CLASSES if c < 11]].sum(axis=1)
    f["obs_log_s_2018"] = np.log1p(raw.s_m2)
    f["obs_built_cell_share"] = raw.n_built / n
    f["obs_built50_cell_share"] = raw.n_built50 / n
    f["obs_mean_frac_built_cells"] = raw.s_m2 / (100 * raw.n_built.clip(lower=1))
    f["obs_s_per_roof"] = raw.s_m2 / (roof + EPS)
    f["obs_nres_share"] = raw.n_nres / raw.n_built.clip(lower=1)
    f["obs_msz_share"] = msz_all / raw.msz_n_valid
    f["obs_msz_res_le3m_share"] = raw.msz_11 / (built_sp + EPS)
    f["obs_msz_res_3_6m_share"] = raw.msz_12 / (built_sp + EPS)
    f["obs_msz_res_gt6m_share"] = raw[["msz_13", "msz_14", "msz_15"]].sum(axis=1) / (built_sp + EPS)
    f["obs_msz_nres_share"] = raw[[f"msz_{c}" for c in range(21, 26)]].sum(axis=1) / (built_sp + EPS)
    f["obs_msz_open_highveg_share"] = raw.msz_3 / (open_sp + EPS)
    f["obs_msz_built_of_msz"] = built_sp / (msz_all + EPS)
    f["obs_height_agbh"] = raw.h_agbh_mean_nonzero
    f["obs_height_anbh"] = raw.h_anbh_mean_nonzero
    return f


def evaluate(feats: pd.DataFrame) -> None:
    t, dep = load()
    obs = list(feats.columns)
    t = t.merge(feats.reset_index(), on=KEY, how="left", validate="one_to_one")
    print("non-missing obs features:", {c: int(t[c].notna().sum()) for c in obs})
    specs = [("gbm_footprints", db.ATRIBUTI),
             ("gbm_ghsl_observed_2018_only", obs),
             ("gbm_ghsl_static_only", ev.GHSL_STATIC),
             ("gbm_footprints_ghsl_static", db.ATRIBUTI + ev.GHSL_STATIC),
             ("gbm_footprints_ghsl_observed_2018", db.ATRIBUTI + obs),
             ("gbm_footprints_ghsl_static_observed_2018", db.ATRIBUTI + ev.GHSL_STATIC + obs)]
    _, rows = run_oof(t, dep, specs)
    tidy = db.summarize(pd.DataFrame(rows).drop(columns="seed").to_dict("records"))
    tidy.to_csv(OUT / "r3_ghsl_observed_tidy.csv", index=False, float_format="%.4f")
    sel = tidy[((tidy.analysis == "metrics") & tidy.stat.isin(["oof_r2_log", "oof_medape"]))
               | ((tidy.analysis == "ratio_by_change_2002_2011") & (tidy.subset == "all")
                  & (tidy.stat == "median_ratio"))]
    sel.to_csv(OUT / "r3_ghsl_observed.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    m = sel[sel.analysis == "metrics"].pivot_table(index="estimator", columns=["stat", "protocol"],
                                                   values="mean", sort=False)
    print(m.to_string(float_format=lambda v: f"{v:.3f}"))
    for protocol in db.PROTOKOLI:
        db.show(tidy, "ratio_by_change_2002_2011", "all", "median_ratio", protocol)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config.ensure_dirs(RAST_DIR, OUT)
    tiles = sys.argv[1].split(",")
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bufrac", "nres", "msz"]
    if RAW_CSV.exists():
        raw = pd.read_csv(RAW_CSV).set_index(KEY)
    else:
        tifs = fetch(tiles, keys)
        raw = raw_stats(tifs)
        raw.to_csv(RAW_CSV)
        print("WROTE", RAW_CSV)
    for k in ("n_nres", "bufrac_n_valid"):
        if k not in raw:
            raw[k] = np.nan
    feats = build_features(raw)
    feats = feats.dropna(axis=1, how="all")
    feats.reset_index().to_csv(FEAT_CSV, index=False, float_format="%.6g")
    print("WROTE", FEAT_CSV, "| rows", len(feats))
    print(feats.describe().T.to_string(float_format=lambda x: f"{x:.3g}"))
    evaluate(feats)


if __name__ == "__main__":
    main()
