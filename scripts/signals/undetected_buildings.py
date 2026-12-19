import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from scripts import config

# R4: per-building test of "Sentinel-2 detected built surface is lower than mapped roof
# area where houses are abandoned".
# fetch: Overture buildings inside a lon/lat box from the public S3 bucket with plain
# HTTP range requests (duckdb extensions host is not reachable here): read each file's
# footer, keep row groups whose bbox statistics intersect the box, download only the
# id, geometry and bbox column chunks of those row groups, filter rows by bbox.
# assign: building centroid in settlement polygon (EPSG:32634).
# features / evaluate: see below.

BASE = "https://overturemaps-us-west-2.s3.amazonaws.com/"
COLS = ["id", "geometry", "bbox"]
FOOTER_GUESS = 2_000_000
OUT_DIR = config.SIGNALS_RAST / "overture"
BUILDINGS = OUT_DIR / "buildings_serbia_assigned.parquet"


def list_keys(prefix: str) -> list[tuple[str, int]]:
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = requests.get(BASE, params=params, timeout=120)
        r.raise_for_status()
        import xml.etree.ElementTree as ET
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        root = ET.fromstring(r.content)
        for c in root.findall("s:Contents", ns):
            keys.append((c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)))
        if root.find("s:IsTruncated", ns).text != "true":
            return keys
        token = root.find("s:NextContinuationToken", ns).text


class RangeFile(io.RawIOBase):
    # Read-only file over a dict of downloaded byte ranges; misses are fetched.
    def __init__(self, url: str, size: int, session: requests.Session):
        self.url, self.size, self.s, self.p, self.chunks = url, size, session, 0, []
        self.n_bytes = 0

    def fetch(self, start: int, end: int) -> None:   # end exclusive
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"},
                               timeout=300)
                r.raise_for_status()
                if len(r.content) != end - start:
                    raise IOError("short read")
                self.chunks.append((start, r.content))
                self.n_bytes += end - start
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else (self.p + o if w == 1 else self.size + o)
        return self.p

    def readinto(self, b):
        n = min(len(b), self.size - self.p)
        for start, data in self.chunks:
            if start <= self.p and self.p + n <= start + len(data):
                off = self.p - start
                b[:n] = data[off:off + n]
                self.p += n
                return n
        self.fetch(self.p, self.p + n)
        return self.readinto(b)


def rg_box(rg, names: dict) -> tuple:
    out = []
    for k in ("bbox.xmin", "bbox.xmax", "bbox.ymin", "bbox.ymax"):
        st = rg.column(names[k]).statistics
        out.append((st.min, st.max))
    return out


def fetch_file(key: str, size: int, box: tuple, out: Path) -> dict:
    if out.exists():
        return {"key": key, "skipped": True}
    lon0, lat0, lon1, lat1 = box
    s = requests.Session()
    f = RangeFile(BASE + key, size, s)
    f.fetch(max(0, size - FOOTER_GUESS), size)
    md = pq.ParquetFile(f).metadata
    rg0 = md.row_group(0)
    names = {rg0.column(j).path_in_schema: j for j in range(rg0.num_columns)}
    keep = []
    for i in range(md.num_row_groups):
        (x0, _), (_, x1), (y0, _), (_, y1) = rg_box(md.row_group(i), names)
        # row group extent: min of xmin, max of xmax, ...
        if x0 <= lon1 and x1 >= lon0 and y0 <= lat1 and y1 >= lat0:
            keep.append(i)
    tables = []
    want = [j for p, j in names.items() if p.split(".")[0] in COLS]
    for i in keep:
        rg = md.row_group(i)
        for j in want:
            c = rg.column(j)
            start = c.dictionary_page_offset or c.data_page_offset
            if c.dictionary_page_offset is not None:
                start = min(start, c.data_page_offset)
            f.fetch(start, start + c.total_compressed_size)
        t = pq.ParquetFile(f).read_row_group(i, columns=COLS)
        bb = t.column("bbox")
        m = pc.and_(pc.and_(pc.less_equal(pc.struct_field(bb, "xmin"), lon1),
                            pc.greater_equal(pc.struct_field(bb, "xmax"), lon0)),
                    pc.and_(pc.less_equal(pc.struct_field(bb, "ymin"), lat1),
                            pc.greater_equal(pc.struct_field(bb, "ymax"), lat0)))
        tables.append(t.filter(m))
    n = 0
    if tables:
        t = pa.concat_tables(tables)
        n = t.num_rows
        if n:
            pq.write_table(t, out.with_suffix(".part"), compression="zstd")
            out.with_suffix(".part").rename(out)
    if not n:
        out.write_bytes(b"")   # marker: file has nothing in the box
    return {"key": key, "row_groups": md.num_row_groups, "kept_rg": len(keep), "rows": n,
            "bytes": f.n_bytes}


def fetch(release: str, box_arg: str) -> None:
    box = tuple(float(v) for v in box_arg.split(","))   # lon0,lat0,lon1,lat1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keys = list_keys(f"release/{release}/theme=buildings/type=building/")
    print(f"release {release}: {len(keys)} files, {sum(s for _, s in keys) / 1e9:.1f} GB total",
          flush=True)
    t0, total, log = time.time(), 0, []

    def job(ks):
        k, sz = ks
        return fetch_file(k, sz, box, OUT_DIR / (Path(k).name.split("-c000")[0] + ".parquet"))

    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(job, keys)):
            log.append(r)
            total += r.get("bytes", 0)
            if r.get("rows"):
                print(f"{i}: {r}", flush=True)
            if i % 50 == 0:
                print(f"{i}/{len(keys)} files | {total / 1e9:.2f} GB | {time.time() - t0:.0f} s",
                      flush=True)
    pd.DataFrame(log).to_csv(OUT_DIR / f"fetch_log_{release}.csv", index=False)
    print(f"done: {total / 1e9:.2f} GB downloaded in {time.time() - t0:.0f} s")


def assign() -> None:
    # Centroid-in-polygon assignment; keeps id, settlement key, footprint area (m2, UTM)
    # and the WGS84 WKB for the zonal step.
    import geopandas as gpd
    import numpy as np
    import shapely
    from scripts.signals.common import KEY, load_settlements
    nas = load_settlements()
    tree = shapely.STRtree(nas.geometry.values)
    parts = []
    files = sorted(p for p in OUT_DIR.glob("part-*.parquet") if p.stat().st_size > 0)
    for p in files:
        t = pq.read_table(p, columns=["id", "geometry"])
        g = gpd.GeoSeries(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)),
                          crs=4326)
        u = g.to_crs(nas.crs)
        cen = shapely.centroid(u.values)
        b_idx, n_idx = tree.query(cen, predicate="within")
        if len(np.unique(b_idx)) != len(b_idx):
            raise ValueError("centroid inside two settlement polygons")
        parts.append(pd.DataFrame({
            "id": t.column("id").to_numpy(zero_copy_only=False)[b_idx],
            KEY: nas[KEY].to_numpy()[n_idx],
            "area_m2": shapely.area(u.values[b_idx]),
            "wkb": t.column("geometry").to_numpy(zero_copy_only=False)[b_idx]}))
        print(f"{p.name}: {t.num_rows} in box, {len(b_idx)} in settlements", flush=True)
    b = pd.concat(parts, ignore_index=True)
    dup = int(b["id"].duplicated().sum())
    print(f"buildings assigned: {len(b)} | duplicate ids dropped: {dup} | settlements "
          f"with >= 1 building: {b[KEY].nunique()} of {len(nas)}")
    b = b.drop_duplicates("id")
    b.to_parquet(BUILDINGS, index=False)
    print("WROTE", BUILDINGS)



def detect_per_building(bufrac_tifs: list[Path]) -> pd.DataFrame:
    # Coverage-weighted mean GHS-BUILT-S 2018 10 m value inside each footprint (0-100,
    # nodata 255 skipped), read per settlement window. Returns id, key, area, det_frac.
    import geopandas as gpd
    import numpy as np
    import rasterio
    import shapely
    from exactextract import exact_extract
    from exactextract.raster import NumPyRasterSource
    from rasterio.windows import from_bounds
    from scripts.signals.common import KEY
    b = pd.read_parquet(BUILDINGS)
    out = []
    srcs = [rasterio.open(t) for t in bufrac_tifs]
    crs = srcs[0].crs
    geo = gpd.GeoSeries(shapely.from_wkb(b.wkb.values), crs=4326).to_crs(crs)
    b = b.drop(columns="wkb")
    t0 = time.time()
    for i, (key, idx) in enumerate(b.groupby(KEY).indices.items()):
        g = geo.iloc[idx]
        x0, y0, x1, y1 = g.total_bounds
        res = np.full(len(idx), np.nan)
        for src in srcs:
            bb = src.bounds
            if x1 <= bb.left or x0 >= bb.right or y1 <= bb.bottom or y0 >= bb.top:
                continue
            w = from_bounds(max(x0, bb.left), max(y0, bb.bottom), min(x1, bb.right),
                            min(y1, bb.top), src.transform)
            w = w.round_offsets(op="floor").round_lengths(op="ceil")
            w = rasterio.windows.Window(w.col_off, w.row_off, w.width + 1, w.height + 1)
            a = src.read(1, window=w, boundless=True, fill_value=255).astype("float64")
            wb = rasterio.windows.bounds(w, src.transform)
            r = NumPyRasterSource(a, wb[0], wb[1], wb[2], wb[3], nodata=255.0,
                                  srs_wkt=crs.to_wkt())
            gdf = gpd.GeoDataFrame({"k": np.arange(len(idx))}, geometry=g.values, crs=crs)
            m = exact_extract(r, gdf, ["mean"], include_cols=["k"], output="pandas")
            v = m["mean"].to_numpy()
            res = np.where(np.isnan(res), v, res)   # first tile with data wins
        out.append(pd.DataFrame({"id": b["id"].values[idx], KEY: key,
                                 "area_m2": b.area_m2.values[idx], "det_pct": res}))
        if i % 500 == 0:
            print(f"{i} settlements, {time.time() - t0:.0f} s", flush=True)
    return pd.concat(out, ignore_index=True)


def settlement_features(pb: pd.DataFrame) -> pd.DataFrame:
    from scripts.signals.common import KEY
    d = pb.dropna(subset=["det_pct"]).assign(det=lambda x: x.det_pct / 100)
    g = d.groupby(KEY)
    f = pd.DataFrame({
        "ub_n_buildings_measured": g.size(),
        "ub_share_det_lt_025": g.det.apply(lambda v: (v < 0.25).mean()),
        "ub_share_det_lt_050": g.det.apply(lambda v: (v < 0.5).mean()),
        "ub_mean_det": g.det.mean(),
        "ub_mean_det_area_w": g.apply(lambda x: (x.det * x.area_m2).sum() / x.area_m2.sum(),
                                      include_groups=False),
        "ub_area_share_det_lt_025": g.apply(
            lambda x: x.area_m2[x.det < 0.25].sum() / x.area_m2.sum(), include_groups=False),
        "ub_area_share_det_lt_050": g.apply(
            lambda x: x.area_m2[x.det < 0.5].sum() / x.area_m2.sum(), include_groups=False),
    })
    f["ub_n_buildings_total"] = pb.groupby(KEY).size()
    return f


UB_GROUP = ["ub_share_det_lt_025", "ub_share_det_lt_050", "ub_mean_det", "ub_mean_det_area_w",
            "ub_area_share_det_lt_025", "ub_area_share_det_lt_050"]


def evaluate_group(feats: pd.DataFrame) -> None:
    import numpy as np
    from scipy.stats import spearmanr
    from scripts.analysis import depopulation_bias as db
    from scripts.signals import evaluate as ev
    from scripts.signals.common import KEY
    from scripts.signals.size_confound import SIZE_EDGES, SIZE_LABELS, load, run_oof
    out = config.SIGNALS2_OUT
    t, dep = load()
    t = t.merge(feats.reset_index(), on=KEY, how="left", validate="one_to_one")
    print("settlements in model table with features:", int(t[UB_GROUP[0]].notna().sum()),
          "of", len(t))
    # (i) Spearman with census variables and the GBM-footprints residual (round-1 OOF,
    # municipality protocol, seed mean), raw and within pop_2011 size classes
    oof = pd.read_csv(config.SIGNALS2_OUT / "r1_oof_seed_mean.csv")[[KEY, "gbm_footprints__opstina"]]
    t = t.merge(oof, on=KEY, how="left", validate="one_to_one")
    t["gbm_footprints_log_residual"] = np.log1p(t.gbm_footprints__opstina) - t.ylog
    d = t[dep].copy()
    d["size_class"] = pd.cut(d.pop_2011, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    rows = []
    targets = ["share_unoccupied", "change_2002_2011", "change_2011_2022",
               "gbm_footprints_log_residual"]
    for c in UB_GROUP:
        for tgt in targets:
            for sc in ["all"] + SIZE_LABELS:
                s = d if sc == "all" else d[d.size_class == sc]
                ok = s[c].notna() & s[tgt].notna()
                rho = spearmanr(s.loc[ok, c], s.loc[ok, tgt]).statistic if ok.sum() > 2 else np.nan
                rows.append({"feature": c, "target": tgt, "size_class": sc, "n": int(ok.sum()),
                             "spearman_rho": rho})
    sp = pd.DataFrame(rows)
    sp.to_csv(out / "r4_undetected_spearman.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(sp.pivot_table(index=["feature", "size_class"], columns="target", values="spearman_rho",
                         sort=False).to_string(float_format=lambda v: f"{v:.3f}"))
    # (ii) the group in the protocol; NaN rows stay NaN (HGB handles missing)
    specs = [("gbm_footprints", db.ATRIBUTI),
             ("gbm_footprints_undetected_buildings", db.ATRIBUTI + UB_GROUP),
             ("gbm_footprints_ghsl_static", db.ATRIBUTI + ev.GHSL_STATIC),
             ("gbm_footprints_ghsl_static_undetected_buildings",
              db.ATRIBUTI + ev.GHSL_STATIC + UB_GROUP)]
    _, rr = run_oof(t, dep, specs)
    tidy = db.summarize(pd.DataFrame(rr).drop(columns="seed").to_dict("records"))
    tidy.to_csv(out / "r4_undetected_tidy.csv", index=False, float_format="%.4f")
    sel = tidy[((tidy.analysis == "metrics") & tidy.stat.isin(["oof_r2_log", "oof_medape"]))
               | ((tidy.analysis == "ratio_by_change_2002_2011") & (tidy.subset == "all")
                  & (tidy.stat == "median_ratio"))]
    sel.to_csv(out / "r4_undetected_buildings.csv", index=False, float_format="%.4f")
    m = sel[sel.analysis == "metrics"].pivot_table(index="estimator", columns=["stat", "protocol"],
                                                   values="mean", sort=False)
    print(m.to_string(float_format=lambda v: f"{v:.3f}"))
    for protocol in db.PROTOKOLI:
        db.show(tidy, "ratio_by_change_2002_2011", "all", "median_ratio", protocol)


def features() -> None:
    import shutil
    from scripts.signals import ghsl_observed as go
    out = config.SIGNALS2_OUT
    pb_path = out / "r4_per_building_detection.parquet"
    if pb_path.exists():
        pb = pd.read_parquet(pb_path)
    else:
        tifs = sorted(go.RAST_DIR.glob("GHS_BUILT_S_E2018_GLOBE_R2023A_54009_10_V1_0_*.tif"))
        print("BUFRAC tiles:", [t.name for t in tifs])
        pb = detect_per_building(tifs)
        pb.to_parquet(pb_path, index=False)
    print(f"buildings: {len(pb)} | with detection value: {int(pb.det_pct.notna().sum())}")
    print(pb.det_pct.describe().to_string())
    f = settlement_features(pb)
    f.reset_index().to_csv(out / "undetected_buildings_features.csv", index=False,
                           float_format="%.6g")
    print("settlements with features:", len(f))
    evaluate_group(f)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        fetch(sys.argv[2], sys.argv[3])
    elif cmd == "assign":
        assign()
    elif cmd == "features":
        features()
    else:
        raise SystemExit(f"unknown command {cmd}")
