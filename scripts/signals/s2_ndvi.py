import json
import re
import subprocess
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features, windows
from rasterio.warp import Resampling, reproject
from shapely.geometry import box

from scripts import config
from scripts.signals.common import KEY, load_settlements
from scripts.signals.ghsl import RAST_DIR as GHSL_DIR, TILE as GHSL_TILE

# E3: summer 2022 Sentinel-2 L2A NDVI inside built-up 100 m cells per settlement, as a
# neglect / occupancy proxy. Scenes come from the public COG bucket (Element84 / AWS
# open data), read at the 20 m overview, masked by SCL, averaged to the GHSL 100 m
# Mollweide grid and accumulated over tiles and scenes (mean of available values).

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIX = "sentinel-s2-l2a-cogs/34/T"
MONTHS = [(2022, 6), (2022, 7), (2022, 8)]
DATE_MIN, DATE_MAX = "20220615", "20220831"
MAX_CLOUD = 10.0             # % per scene (eo:cloud_cover)
SCENES_PER_TILE = 2
SCL_OK = {4, 5, 7}           # vegetation, bare soil, unclassified (not cloud/shadow/water)
BUILT_MIN_M2 = 500           # GHS-BUILT-S 2020 per 100 m cell: 5% built counts as built
RING_MAX_M2 = 50             # cells with < 0.5% built are the non-built ring
MIN_CELLS = 3

S2_DIR = config.SIGNALS_RAST / "s2"
TILES_CSV = config.SIGNALS_OUT / "s2_tiles.csv"
OUT_CSV = config.SIGNALS_OUT / "s2_ndvi_features.csv"
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MULTIRANGE": "YES", "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
            "GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "2"}


def http_get(url: str) -> bytes:
    return subprocess.run(["curl", "-sS", "-f", "--retry", "3", url], check=True,
                          capture_output=True).stdout


def list_prefixes(prefix: str) -> list[str]:
    xml = http_get(f"{BUCKET}/?list-type=2&prefix={prefix}&delimiter=/").decode()
    return re.findall(r"<Prefix>([^<]+)</Prefix>", xml)[1:]


def scene_items(square: str) -> list[dict]:
    items = []
    for y, m in MONTHS:
        for p in list_prefixes(f"{PREFIX}/{square}/{y}/{m}/"):
            sid = p.rstrip("/").split("/")[-1]
            date = sid.split("_")[2]
            if not DATE_MIN <= date <= DATE_MAX:
                continue
            d = json.loads(http_get(f"{BUCKET}/{p}{sid}.json"))
            items.append({"square": square, "scene": sid, "date": date, "prefix": p,
                          "cloud": d["properties"].get("eo:cloud_cover"),
                          "nodata": d["properties"].get("s2:nodata_pixel_percentage"),
                          "bbox": d["bbox"]})
    return items


def select_tiles(serbia_ll) -> pd.DataFrame:
    # squares of 34T whose footprint (bbox of a July 2022 scene) intersects Serbia
    if TILES_CSV.exists():
        return pd.read_csv(TILES_CSV)
    squares = [p.rstrip("/").split("/")[-1] for p in list_prefixes(f"{PREFIX}/")]
    rows = []
    for sq in squares:
        # a scene at the swath edge has a small bbox, so test scenes until one intersects
        hit = False
        for p in list_prefixes(f"{PREFIX}/{sq}/2022/7/"):
            sid = p.rstrip("/").split("/")[-1]
            bbox = json.loads(http_get(f"{BUCKET}/{p}{sid}.json"))["bbox"]
            if box(*bbox).intersects(serbia_ll):
                hit = True
                break
        if not hit:
            continue
        items = scene_items(sq)
        ok = [i for i in items if i["cloud"] is not None and i["cloud"] <= MAX_CLOUD]
        ok.sort(key=lambda i: (i["nodata"] or 0) + i["cloud"])
        print(f"{sq}: {len(items)} scenes Jun15-Aug31, {len(ok)} with cloud <= {MAX_CLOUD}%",
              flush=True)
        for rank, i in enumerate(ok[:SCENES_PER_TILE]):
            rows.append({**{k: v for k, v in i.items() if k != "bbox"}, "rank": rank,
                         "minx": i["bbox"][0], "miny": i["bbox"][1],
                         "maxx": i["bbox"][2], "maxy": i["bbox"][3]})
    df = pd.DataFrame(rows)
    df.to_csv(TILES_CSV, index=False)
    return df


def grid(naselja: gpd.GeoDataFrame):
    # GHSL 100 m Mollweide grid, window around Serbia; returns S2020, transform, crs
    with rasterio.open(GHSL_DIR / f"GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_{GHSL_TILE}.tif") as r:
        b = naselja.to_crs(r.crs).total_bounds
        w = windows.from_bounds(b[0] - 2000, b[1] - 2000, b[2] + 2000, b[3] + 2000,
                                r.transform).round_offsets().round_lengths()
        s = r.read(1, window=w, masked=True).filled(0).astype("float32")
        return s, r.window_transform(w), r.crs


def scene_ndvi_100m(prefix: str, scene: str, dst_shape, dst_transform, dst_crs) -> np.ndarray:
    # NDVI at 20 m (overview of B04/B08 at SCL resolution), SCL-masked, averaged to 100 m
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(f"{BUCKET}/{prefix}SCL.tif") as scl_src:
            scl = scl_src.read(1)
            tr, crs = scl_src.transform, scl_src.crs
        shp = scl.shape
        bands = {}
        for b in ("B04", "B08"):
            with rasterio.open(f"{BUCKET}/{prefix}{b}.tif") as src:
                bands[b] = src.read(1, out_shape=shp).astype("float32")
    red, nir = bands["B04"], bands["B08"]
    ok = np.isin(scl, list(SCL_OK)) & (red > 0) & (nir > 0)
    ndvi = np.full(shp, np.nan, dtype="float32")
    ndvi[ok] = (nir[ok] - red[ok]) / (nir[ok] + red[ok])
    out = np.full(dst_shape, np.nan, dtype="float32")
    reproject(ndvi, out, src_transform=tr, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=np.nan,
              resampling=Resampling.average)
    return out


def build_mosaic(tiles: pd.DataFrame, shape, transform, crs) -> np.ndarray:
    S2_DIR.mkdir(parents=True, exist_ok=True)
    acc_sum = np.zeros(shape, dtype="float64")
    acc_n = np.zeros(shape, dtype="int16")
    t0 = time.time()
    for _, row in tiles.iterrows():
        cache = S2_DIR / f"{row.scene}_ndvi100.npy"
        if cache.exists():
            a = np.load(cache)
        else:
            try:
                a = scene_ndvi_100m(row.prefix, row.scene, shape, transform, crs)
            except Exception as e:     # record and continue, coverage is reported
                print(f"  FAILED {row.scene}: {e}", flush=True)
                continue
            np.save(cache, a)
        v = np.isfinite(a)
        acc_sum[v] += a[v]
        acc_n[v] += 1
        print(f"  {row.scene} cloud {row.cloud:.2f}% nodata {row.nodata:.1f}% | valid 100 m "
              f"cells {int(v.sum()):,} | {time.time() - t0:.0f}s", flush=True)
    mosaic = np.where(acc_n > 0, acc_sum / np.maximum(acc_n, 1), np.nan).astype("float32")
    prof = {"driver": "GTiff", "height": shape[0], "width": shape[1], "count": 1,
            "dtype": "float32", "crs": crs, "transform": transform, "nodata": np.nan,
            "compress": "deflate"}
    with rasterio.open(S2_DIR / "s2_ndvi_summer2022_100m_54009.tif", "w", **prof) as dst:
        dst.write(mosaic, 1)
    return mosaic


def per_settlement(naselja, s2020, ndvi, transform, crs) -> pd.DataFrame:
    pol = naselja.to_crs(crs)
    lab = features.rasterize(((g, i + 1) for i, g in enumerate(pol.geometry)),
                             out_shape=s2020.shape, transform=transform, fill=0,
                             all_touched=False, dtype="int32")
    d = pd.DataFrame({"lab": lab.ravel(), "s": s2020.ravel(), "ndvi": ndvi.ravel()})
    d = d[d.lab > 0]
    d["key"] = naselja[KEY].to_numpy()[d.lab.to_numpy() - 1]
    cells = d.groupby("key").size()
    v = d[np.isfinite(d.ndvi)]
    built = v[v.s >= BUILT_MIN_M2].groupby("key").ndvi
    ring = v[v.s < RING_MAX_M2].groupby("key").ndvi
    f = pd.DataFrame(index=pd.Index(naselja[KEY].to_numpy(), name=KEY))
    f["n_cells"] = cells.reindex(f.index).fillna(0)
    f["n_valid"] = v.groupby("key").size().reindex(f.index).fillna(0)
    f["n_built_valid"] = built.size().reindex(f.index).fillna(0)
    f["s2_ndvi_built_mean"] = built.mean()
    f["s2_ndvi_built_std"] = built.std()
    f["s2_ndvi_built_p90"] = built.quantile(0.9)
    f["s2_ndvi_ring_mean"] = ring.mean()
    f["s2_ndvi_built_minus_ring"] = f.s2_ndvi_built_mean - f.s2_ndvi_ring_mean
    few = f.n_built_valid < MIN_CELLS
    f.loc[few, ["s2_ndvi_built_mean", "s2_ndvi_built_std", "s2_ndvi_built_p90",
                "s2_ndvi_built_minus_ring"]] = np.nan
    return f


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config.ensure_dirs(S2_DIR, config.SIGNALS_OUT)
    naselja = load_settlements()
    serbia_ll = naselja.to_crs(4326).geometry.make_valid().buffer(0.01).union_all()
    tiles = select_tiles(serbia_ll)
    print(f"scenes selected: {len(tiles)} over {tiles.square.nunique()} squares: "
          f"{sorted(tiles.square.unique())}")
    s2020, transform, crs = grid(naselja)
    ndvi = build_mosaic(tiles, s2020.shape, transform, crs)
    f = per_settlement(naselja, s2020, ndvi, transform, crs)
    f.reset_index().to_csv(OUT_CSV, index=False, float_format="%.5g")
    print("WROTE", OUT_CSV)
    print(f"coverage: settlements {len(f)} | with any valid NDVI cell {int((f.n_valid > 0).sum())}"
          f" | with built mean (>= {MIN_CELLS} built valid cells) "
          f"{int(f.s2_ndvi_built_mean.notna().sum())} | with ring mean "
          f"{int(f.s2_ndvi_ring_mean.notna().sum())}")
    print(f.describe().T.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
