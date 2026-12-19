# GHSL observed 2018, 10 m (BUILT-S BUFRAC and NRES), per polygon locality; cell centre in polygon,
# sums additive across tiles. Features as in scripts/signals/ghsl_observed.py (bufrac + nres part).
import glob, sys, zipfile, os
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
R = "data/mexico/raw/ghsl"; MG = "data/mexico/raw/mg"; OUT = "data/mexico/out/mx"

def tifs(kind):
    pat = "GHS_BUILT_S_NRES_E2018" if kind == "nres" else "GHS_BUILT_S_E2018"
    out = []
    for z in sorted(glob.glob(f"{R}/{pat}_GLOBE*.zip")):
        with zipfile.ZipFile(z) as zz:
            n = [m for m in zz.namelist() if m.endswith(".tif")][0]
            p = f"{R}/{os.path.basename(n)}"
            if not os.path.exists(p): zz.extract(n, R); os.rename(f"{R}/{n}", p) if f"{R}/{n}" != p else None
            out.append(p)
    return out

def polys():
    parts = []
    for s in range(1, 33):
        L = pyogrio.read_dataframe(f"{MG}/{s:02d}/conjunto_de_datos/{s:02d}l.shp")
        L["key"] = L.CVE_ENT.astype(int)*10**7 + L.CVE_MUN.astype(int)*10**4 + L.CVE_LOC.astype(int)
        parts.append(L[["key","geometry"]].to_crs("ESRI:54009"))
    return pd.concat(parts).dissolve("key").reset_index()

def main():
    P = polys(); print("polygons", len(P), flush=True)
    acc = {k: np.zeros(len(P)) for k in ["n","s_m2","n_built","n_built50","n_nres"]}
    for kind in ("bufrac", "nres"):
        for tp in tifs(kind):
            with rasterio.open(tp) as src:
                b = src.bounds
                sub = P.cx[b.left:b.right, b.bottom:b.top]
                for i, g in zip(sub.index, sub.geometry):
                    x0, y0, x1, y1 = g.bounds
                    x0, y0, x1, y1 = max(x0, b.left), max(y0, b.bottom), min(x1, b.right), min(y1, b.top)
                    if x0 >= x1 or y0 >= y1: continue
                    w = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
                    if w.width < 1 or w.height < 1: continue
                    a = src.read(1, window=w)
                    m = geometry_mask([g], out_shape=a.shape, transform=src.window_transform(w), invert=True)
                    v = a[m]
                    if kind == "bufrac":
                        v = v[v != 255]
                        acc["n"][i] += v.size; acc["s_m2"][i] += v.sum(); acc["n_built"][i] += (v > 0).sum(); acc["n_built50"][i] += (v >= 50).sum()
                    else:
                        acc["n_nres"][i] += (v == 1).sum()
            print(kind, os.path.basename(tp), len(sub), flush=True)
    raw = pd.DataFrame(acc); raw["key"] = P.key.values
    raw.to_csv(f"{OUT}/ghsl_obs_raw.csv", index=False)

if __name__ == "__main__":
    main()
