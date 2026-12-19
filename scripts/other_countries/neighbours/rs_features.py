# 14 atributa otisaka po naselju (iste definicije kao meksiko/kod/features.py), RS (RPJ poligoni), EPSG:32634.
# Zgrada pripada NAJMANJEM poligonu naselja koji sadrži njen centroid (OSM ima ugnježdene lokalitete).
import glob, os, numpy as np, pandas as pd, geopandas as gpd, pyarrow.parquet as pq, shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
VELIKA, SUSED = 200, 50
OV="data/neighbours/raw/overture/rs"; OUT="data/neighbours/out"; os.makedirs(OUT,exist_ok=True)
tr=Transformer.from_crs(4326,32634,always_xy=True)
parts=[]
for f in sorted(glob.glob(f"{OV}/*.parquet")):
    if os.path.getsize(f)==0: continue
    t=pq.read_table(f,columns=["id","geometry"]).to_pandas()
    geo=shapely.from_wkb(t.geometry.values)
    geo=shapely.transform(geo, lambda xy: np.c_[tr.transform(xy[:,0],xy[:,1])])
    c=shapely.centroid(geo); a=shapely.area(geo); L=shapely.length(geo)
    parts.append(pd.DataFrame({"id":t.id.values,"bx":shapely.get_x(c),"by_":shapely.get_y(c),"ba":a,"per":L}))
b=pd.concat(parts,ignore_index=True).drop_duplicates("id"); del parts
print("zgrada u okviru",len(b),flush=True)
b["compact"]=4*np.pi*b.ba/np.clip(b.per.values,1.0,None)**2
b["velika"]=(b.ba>VELIKA).astype("float32")
xy=b[["bx","by_"]].to_numpy(); tree=cKDTree(xy)
b["nn_dist"]=tree.query(xy,k=2,workers=4)[0][:,1]
b["n_50m"]=tree.query_ball_point(xy,SUSED,return_length=True,workers=4)-1
P=gpd.read_parquet("data/neighbours/raw/rs/rs_poligoni.parquet").to_crs(32634)
pts=gpd.GeoDataFrame(b[["id"]],geometry=gpd.points_from_xy(b.bx,b.by_),crs=32634)
j=gpd.sjoin(pts,P[["nkey","area_km2","geometry"]],predicate="within",how="inner")
j=j.sort_values("area_km2").loc[lambda d:~d.index.duplicated(keep="first")]
print("zgrada u naseljima",len(j),flush=True)
bb=b.loc[j.index].assign(nkey=j.nkey.values)
gb=bb.groupby("nkey")
A=gb.agg(n_buildings=("ba","size"),roof_area_m2=("ba","sum"),mean_bsize=("ba","mean"),median_bsize=("ba","median"),
         std_bsize=("ba","std"),mean_compact=("compact","mean"),udeo_velikih=("velika","mean"),
         mean_nn_dist=("nn_dist","mean"),median_nn_dist=("nn_dist","median"),mean_n_50m=("n_50m","mean"))
A["p90_bsize"]=gb.ba.quantile(0.9)
A=P[["nkey","area_km2"]].merge(A.reset_index(),on="nkey",how="left")
A.to_parquet(f"{OUT}/rs_feat.parquet",index=False)
bb[["id","nkey","bx","by_","ba"]].to_parquet(f"{OUT}/rs_bld.parquet",index=False)
print(A.describe().T.round(1).to_string())
