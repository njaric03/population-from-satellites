"""AlphaEarth 2022 embeddings (CC BY 4.0, Source Cooperative copy) averaged per settlement.

Reads only the 80 m overviews over HTTP and caches them in ext/aef/2022. Two means per band:
whole polygon (m) and built-up weighted (w). The built-up weight is a linear map from the
embedding to building density, fitted on settlement means, so no census value is used.
Output: ext/aef_features.parquet
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import rasterize
from shapely import wkb

HERE = Path(__file__).resolve().parent
CACHE = HERE / "ext" / "aef" / "2022"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff")
KEY = "naselje_maticni_broj"

s = gpd.read_file(HERE.parent / "naselja" / "naselje.gpkg", columns=[KEY])
d = pd.read_parquet(HERE / "ext" / "aef" / "aef_index.parquet", columns=["path", "year", "crs", "geom"])
d = d[d.year == 2022]
d = gpd.GeoDataFrame(d, geometry=[wkb.loads(bytes(g)) for g in d.geom], crs=4326)
d = d[d.intersects(s.to_crs(4326).geometry.make_valid().union_all())]
print("tiles", len(d), "settlements", len(s), flush=True)


def fetch(path):
    f = CACHE / (path.split("/")[-1].replace(".tiff", ".npz"))
    if not f.exists():
        url = path.replace("s3://us-west-2.opendata.source.coop", "https://data.source.coop")
        with rasterio.open(url, overview_level=2) as r:
            assert r.count == 64 and r.width == 1024, (r.count, r.width)
            a, tr, crs = r.read(), tuple(r.transform)[:6], r.crs.to_string()
        np.savez(f.with_suffix(".tmp.npz"), a=a, tr=tr, crs=crs)
        os.replace(f.with_suffix(".tmp.npz"), f)
    return f


with ThreadPoolExecutor(6) as ex:
    files = list(ex.map(fetch, d.path))
print("cached MB", round(sum(f.stat().st_size for f in files) / 1e6), flush=True)


def tiles():
    for f in files:
        z = np.load(f)
        a = z["a"].reshape(64, -1).T
        ok = (a != -128).all(1)
        p = s.to_crs(str(z["crs"])).geometry
        tr = Affine(*z["tr"])
        n = z["a"].shape[1]
        # Non-standard bottom-up origin: the affine carries the sign, so pixels map correctly.
        lab = rasterize(((g, i + 1) for i, g in enumerate(p)), out_shape=(n, n), transform=tr, dtype="int32").ravel()
        ok &= lab > 0
        x = a[ok].astype("float32") / 127.5
        yield lab[ok] - 1, np.sign(x) * x ** 2


def mean(weight):
    tot, w = np.zeros((len(s), 64)), np.zeros(len(s))
    for i, x in tiles():
        v = weight(x)
        w += np.bincount(i, v, len(s))
        for k in range(64):
            tot[:, k] += np.bincount(i, v * x[:, k], len(s))
    return tot / np.where(w > 0, w, np.nan)[:, None], w


m, n = mean(lambda x: np.ones(len(x)))
import tabfm_bench as b
t, _ = b.load_table()
pos = pd.Index(s[KEY]).get_indexer(t[KEY])
area = s.to_crs(32634).area.to_numpy()[pos]
dens = np.expm1(t["log_n_building"].to_numpy()) / area if "log_n_building" in t else t["building_density"].to_numpy()
M = m[pos]
fit = np.isfinite(M).all(1) & np.isfinite(dens)
A = np.c_[M[fit], np.ones(fit.sum())]
c = np.linalg.solve(A.T @ A + 1e-3 * np.eye(65), A.T @ dens[fit])
print("corr of linear density map with footprint density", round(float(np.corrcoef(A @ c, dens[fit])[0, 1]), 3))
w, sw = mean(lambda x: np.clip(x @ c[:64] + c[64], 0, None))
w = np.where(np.isfinite(w), w, m)
o = pd.DataFrame(np.c_[m, w], columns=[f"aef_m{k:02d}" for k in range(64)] + [f"aef_w{k:02d}" for k in range(64)])
o.insert(0, KEY, s[KEY].to_numpy())
o["aef_pixels"] = n
o.to_parquet(HERE / "ext" / "aef_features.parquet", index=False)
q = o.set_index(KEY).reindex(t[KEY])
print("settlements without a pixel", int(q.aef_m00.isna().sum()), "median pixels", q.aef_pixels.median(),
      "median norm", float(np.median(np.linalg.norm(np.nan_to_num(M), axis=1))))
