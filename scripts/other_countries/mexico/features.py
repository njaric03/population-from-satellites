# 14 footprint attributes per locality, same definitions as scripts/footprint/per_naselje.py
# (centroid-in-polygon assignment, nn_dist and n_50m over ALL buildings of the box).
# A: polygon localities (MG 2020 layer "l"). B: point-only localities (layer lpr, not in l):
# buildings outside every locality polygon assigned to the nearest point within R_POINT m.
import sys, glob
import numpy as np, pandas as pd, geopandas as gpd, pyarrow.parquet as pq, pyogrio, shapely
from scipy.spatial import cKDTree

MG = "data/mexico/raw/mg"; import os
OV = os.environ.get("OV", "data/mexico/raw/overture/st4"); OUT = os.environ.get("FOUT", "data/mexico/out")
VELIKA, SUSED, R_POINT = 200, 50, 500

def buildings(state):
    if os.environ.get("PO_DRZAVI"):
        t = pq.read_table(f"{os.environ['PO_DRZAVI']}/{state}.parquet").to_pandas()
        return gpd.GeoDataFrame({"id": t.id.values}, geometry=shapely.from_wkb(t.geometry.values), crs=4326)
    parts = []
    for f in glob.glob(f"{OV}/*.parquet"):
        if not os.path.getsize(f): continue
        t = pq.read_table(f, columns=["id", "geometry", "box"], filters=[("box", "=", state)]).to_pandas()
        if len(t): parts.append(t)
    t = pd.concat(parts, ignore_index=True).drop_duplicates("id")
    return gpd.GeoDataFrame({"id": t.id.values}, geometry=shapely.from_wkb(t.geometry.values), crs=4326)

def attrs(g, crs):
    g = g.to_crs(crs)
    g["ba"] = g.geometry.area
    g["compact"] = 4*np.pi*g.ba / np.clip(g.geometry.length.values, 1.0, None)**2
    g["velika"] = (g.ba > VELIKA).astype("float32")
    c = g.geometry.centroid
    xy = np.c_[c.x.values, c.y.values]
    tree = cKDTree(xy)
    g["nn_dist"] = tree.query(xy, k=2)[0][:, 1]
    g["n_50m"] = tree.query_ball_point(xy, SUSED, return_length=True) - 1
    g["bx"], g["by_"] = xy[:, 0], xy[:, 1]
    return g

def agg(df, key):
    gb = df.groupby(key)
    a = gb.agg(n_buildings=("ba","size"), roof_area_m2=("ba","sum"), mean_bsize=("ba","mean"),
               median_bsize=("ba","median"), std_bsize=("ba","std"), mean_compact=("compact","mean"),
               udeo_velikih=("velika","mean"), mean_nn_dist=("nn_dist","mean"),
               median_nn_dist=("nn_dist","median"), mean_n_50m=("n_50m","mean"))
    a["p90_bsize"] = gb.ba.quantile(0.9)
    return a.reset_index()

def main(state):
    L = pyogrio.read_dataframe(f"{MG}/{state}/conjunto_de_datos/{state}l.shp")
    P = pyogrio.read_dataframe(f"{MG}/{state}/conjunto_de_datos/{state}lpr.shp")
    crs = L.crs
    key = lambda d: d.CVE_ENT.astype(int)*10**7 + d.CVE_MUN.astype(int)*10**4 + d.CVE_LOC.astype(int)
    L["key"] = key(L); P["key"] = key(P)
    L = L.dissolve("key", as_index=False)   # some localities are multipart rows
    P = P[~P.key.isin(L.key)].drop_duplicates("key")
    g = attrs(buildings(state), crs)
    print(state, "buildings in box", len(g), "| polygon locs", len(L), "point-only locs", len(P), flush=True)
    pts = gpd.GeoDataFrame(g.drop(columns="geometry"), geometry=gpd.points_from_xy(g.bx, g.by_), crs=crs)
    j = gpd.sjoin(pts, L[["key","geometry"]], predicate="within", how="left")
    j = j[~j.index.duplicated()]
    inpoly = j.key.notna()
    A = agg(j[inpoly], "key")
    L["area_km2"] = L.geometry.area/1e6
    A = L[["key","area_km2"]].merge(A, on="key", how="left")
    A["geom"] = "polygon"
    # B: nearest point-only locality within R_POINT, buildings outside all polygons
    rest = j[~inpoly]
    pxy = np.c_[P.geometry.x.values, P.geometry.y.values]
    d, idx = cKDTree(pxy).query(np.c_[rest.bx.values, rest.by_.values], distance_upper_bound=R_POINT)
    ok = np.isfinite(d)
    rb = rest[ok].copy(); rb["key"] = P.key.values[idx[ok]]
    B = agg(rb, "key")
    # area for B: convex hull of assigned centroids buffered 50 m (no locality boundary exists)
    hull = gpd.GeoDataFrame(rb[["key"]], geometry=gpd.points_from_xy(rb.bx, rb.by_), crs=crs) \
             .dissolve("key").convex_hull.buffer(50).area/1e6
    B = P[["key"]].merge(B, on="key", how="left").merge(hull.rename("area_km2").reset_index(), on="key", how="left")
    B["area_km2"] = B.area_km2.fillna(np.pi*0.05**2)
    B["geom"] = "point"
    # centroid lon/lat for later joins
    out = pd.concat([A, B], ignore_index=True)
    print(state, "buildings: in polygons", int(inpoly.sum()), f"({inpoly.mean():.1%})", "| to points", int(ok.sum()),
          "| unassigned", int((~ok).sum()), flush=True)
    out.to_parquet(f"{OUT}/feat_{state}.parquet", index=False)
    # per-building table for later pixel work (polygon + point assigned)
    pb = pd.concat([j[inpoly][["id","key","bx","by_","ba"]], rb[["id","key","bx","by_","ba"]]])
    pb.to_parquet(f"{OUT}/bld_{state}.parquet", index=False)

if __name__ == "__main__":
    for s in sys.argv[1:]: main(s)
