# AlphaEarth 2022 (Source Coop tge-labs/aef v1 annual) on 20 m overview, per polygon locality in
# 4 states: mean over pixels holding an Overture building centroid (as Serbian m22B) and mean over
# the whole polygon. Windowed COG reads via /vsicurl/, one tile at a time.
import os, sys, time
os.environ.update(GDAL_CACHEMAX="3000", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2",
                  GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff",
                  GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds, Window
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
MG = "data/mexico/raw/mg"; BLD = "data/mexico/out/mx"; OUT = "data/mexico/out/mx/aef"
STATES = ["32", "10", "16", "20"]
os.makedirs(OUT, exist_ok=True)

def deq(x):
    f = x.astype(np.float32) / 127.5
    return np.sign(f) * f * f

def load():
    L = []
    for s in STATES:
        d = pyogrio.read_dataframe(f"{MG}/{s}/conjunto_de_datos/{s}l.shp")
        d["key"] = d.CVE_ENT.astype(int)*10**7 + d.CVE_MUN.astype(int)*10**4 + d.CVE_LOC.astype(int)
        L.append(d[["key","geometry"]])
    L = pd.concat(L).dissolve("key").reset_index()
    B = pd.concat([pd.read_parquet(f"{BLD}/bld_{s}.parquet") for s in STATES])
    B = B[B.key.isin(L.key)]
    return L, B

def do_tile(row, L, B):
    out = f"{OUT}/t_{os.path.basename(row.path)}.npz"
    if os.path.exists(out): return out
    p = row.path.replace("s3://", "/vsicurl/https://s3.us-west-2.amazonaws.com/")
    crs = row.crs
    Lt = L.to_crs(crs); src_crs = L.crs
    with rasterio.open(p, overview_level=0) as src:
        T = src.transform
        xa, xb = sorted([T.c, T.c + T.a*src.width]); ya, yb = sorted([T.f, T.f + T.e*src.height])
        sub = Lt.cx[xa:xb, ya:yb]
        keys, nb, sb, na, sa = [], [], [], [], []
        tr = Transformer.from_crs(src_crs, crs, always_xy=True)
        for k, g in zip(sub.key, sub.geometry):
            x0, y0, x1, y1 = g.bounds
            c0, c1 = sorted([(x0 - T.c)/T.a, (x1 - T.c)/T.a]); r0, r1 = sorted([(y0 - T.f)/T.e, (y1 - T.f)/T.e])
            c0, r0 = max(int(np.floor(c0)), 0), max(int(np.floor(r0)), 0)
            c1, r1 = min(int(np.ceil(c1)), src.width), min(int(np.ceil(r1)), src.height)
            if c1 <= c0 or r1 <= r0: continue
            w = Window(c0, r0, c1 - c0, r1 - r0)
            a = src.read(window=w)                        # (64, h, w) int8
            wt = src.window_transform(w)
            inpoly = geometry_mask([g], out_shape=a.shape[1:], transform=wt, invert=True)
            valid = (a[0] != -128) & inpoly
            bb = B[B.key == k]
            bm = np.zeros_like(valid)
            if len(bb):
                xs, ys = tr.transform(bb.bx.values, bb.by_.values)
                c = ((xs - wt.c) / wt.a).astype(int); r = ((ys - wt.f) / wt.e).astype(int)
                ok = (r >= 0) & (r < bm.shape[0]) & (c >= 0) & (c < bm.shape[1])
                bm[r[ok], c[ok]] = True
            bm &= (a[0] != -128)
            v = deq(a)
            keys.append(k); na.append(valid.sum()); sa.append(v[:, valid].sum(1)); nb.append(bm.sum()); sb.append(v[:, bm].sum(1))
    np.savez(out, key=np.array(keys), na=np.array(na), sa=np.array(sa).reshape(-1, 64), nb=np.array(nb), sb=np.array(sb).reshape(-1, 64))
    return out

def main():
    L, B = load()
    L4326 = L.to_crs(4326); x0, y0, x1, y1 = L4326.total_bounds
    idx = pyogrio.read_dataframe("data/mexico/raw/aef_index.gpkg",
        where=f"year=2022 AND wgs84_east>{x0} AND wgs84_west<{x1} AND wgs84_north>{y0} AND wgs84_south<{y1}")
    idx = idx.set_crs(4326, allow_override=True)
    hit = gpd.sjoin(idx[["path","crs","geometry"]], L4326[["geometry"]], predicate="intersects").drop_duplicates("path")
    print("localities", len(L), "buildings", len(B), "tiles", len(hit), flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(int(os.environ.get("NT", "6"))) as ex:
        for i, o in enumerate(ex.map(lambda r: do_tile(r, L, B), hit.itertuples())):
            if i % 5 == 0: print(i, len(hit), f"{time.time()-t0:.0f}s", flush=True)
    # aggregate (a locality can span tiles; sums are additive; UTM zone overlaps are not, tiles do not overlap within a zone)
    parts = [np.load(f) for f in sorted(__import__("glob").glob(f"{OUT}/t_*.npz"))]
    K = np.concatenate([p["key"] for p in parts]); 
    df = pd.DataFrame({"key": K, "na": np.concatenate([p["na"] for p in parts]), "nb": np.concatenate([p["nb"] for p in parts])})
    SA = np.concatenate([p["sa"] for p in parts]); SB = np.concatenate([p["sb"] for p in parts])
    g = df.groupby("key"); keys = list(g.groups)
    rows = []
    for k, ix in g.indices.items():
        na, nb = df.na.values[ix].sum(), df.nb.values[ix].sum()
        r = {"key": k, "aef_n_poly": na, "aef_n_bld": nb}
        ma = SA[ix].sum(0) / max(na, 1); mb = SB[ix].sum(0) / max(nb, 1)
        r |= {f"aefP_{j:02d}": (ma[j] if na else np.nan) for j in range(64)}
        r |= {f"aefB_{j:02d}": (mb[j] if nb else np.nan) for j in range(64)}
        rows.append(r)
    pd.DataFrame(rows).to_parquet(f"{OUT}/aef_features_4drzave.parquet", index=False)
    print("done", len(rows), f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
