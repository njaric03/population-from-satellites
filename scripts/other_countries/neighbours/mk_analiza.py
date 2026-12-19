# Hrvatska: isti protokol kao Srbija/Meksiko (HGB na log1p, GroupKFold po opštini i po županiji, 5 semena,
# korpe po prethodnom trendu 2001-2011, kontrola veličine: OLS sa kontrolama + rang, jaz unutar klasa uz bootstrap).
import sys, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
OUT="data/neighbours/out"; TAG=sys.argv[1] if len(sys.argv)>1 else "hr"
BEZ = sys.argv[2].split(",") if len(sys.argv)>2 and sys.argv[2] else []
SEMENA=[0,1,2,3,4]; CFG={"max_iter":400,"learning_rate":0.05,"max_depth":6,"l2_regularization":1.0}
FP_LOG=["n_buildings","roof_area_m2","mean_bsize","median_bsize","std_bsize","p90_bsize","mean_nn_dist","median_nn_dist","mean_n_50m","building_density","area_km2"]
FP_LIN=["mean_compact","udeo_velikih","built_fraction"]; ATR=FP_LOG+FP_LIN
GR=[-np.inf,-0.4,-0.3,-0.2,-0.1,0.0,np.inf]; OZ=["< -40%","-40..-30%","-30..-20%","-20..-10%","-10..0%",">= 0%"]
SE=[0,100,250,500,1000,5000,np.inf]; SL=["<100","100-250","250-500","500-1000","1000-5000",">5000"]
DEP,STAB,NB=-0.30,-0.10,2000
f=pd.read_parquet(f"{OUT}/mk_feat.parquet")
p=pd.read_csv("data/neighbours/raw/mk/mk_naselja_final.csv")
p=p.rename(columns={"Population":"pop21","pop02":"pop11","pop94":"pop01","Settlement":"naselje","opst":"jls"})
# visa jedinica: MK nema regije u podacima; 8 prostornih grupa opstina (k-means na centroidima naselja), seme 0
from sklearn.cluster import KMeans
import geopandas as gpd
P=gpd.read_parquet("data/neighbours/raw/mk/mk_poligoni.parquet"); P["cx"]=P.geometry.centroid.x; P["cy"]=P.geometry.centroid.y
p=p.merge(P[["nkey","cx","cy"]],on="nkey",how="left")
oc=p.groupby("jls")[["cx","cy"]].mean().dropna()
oc["zup"]=KMeans(8,random_state=0,n_init=10).fit_predict(oc[["cx","cy"]]).astype(str)
p=p.merge(oc[["zup"]],left_on="jls",right_index=True,how="left")
t=f.merge(p[["nkey","zup","jls","naselje","pop21","pop11","pop01"]],on="nkey",validate="one_to_one")
t=t[t.zup.notna()]
if BEZ: t=t[~t.zup.isin(BEZ)]
for c in ["n_buildings","roof_area_m2"]+[x for x in ATR if x not in ("building_density","built_fraction","area_km2")]: t[c]=t[c].fillna(0)
t["building_density"]=t.n_buildings/t.area_km2.clip(lower=1e-6)
t["built_fraction"]=(t.roof_area_m2/(t.area_km2*1e6).clip(lower=1)).clip(0,1)
t["raw_n_buildings"],t["raw_area_km2"]=t.n_buildings,t.area_km2
for c in FP_LOG: t[c]=np.log1p(t[c].clip(lower=0))
t["pop"]=t.pop21.astype(float); t["ylog"]=np.log1p(t["pop"])
t["mun"]=(t.zup.astype(str)+"|"+t.jls.astype(str)).astype("category").cat.codes
t["state"]=t.zup.astype("category").cat.codes
t["c0111"]=np.where(t.pop01>0,t.pop11/t.pop01-1,np.nan); t["c1121"]=np.where(t.pop11>0,t.pop21/t.pop11-1,np.nan)
t=t.reset_index(drop=True)
print(f"[{TAG}] naselja {len(t)} | opstina {t.mun.nunique()} | zupanija {t.state.nunique()} | bez {BEZ}")
print(" pop21 kvantili",t.pop21.quantile([.1,.25,.5,.75,.9]).round(0).tolist(),"| bez zgrada",int((t.raw_n_buildings==0).sum()))
def oof(X,fl,seed):
    pr=np.full(len(t),np.nan); Xa=t[X].to_numpy("float64"); y=t.ylog.to_numpy()
    for tr,va in fl:
        m=HistGradientBoostingRegressor(**CFG,random_state=seed).fit(Xa[tr],y[tr]); pr[va]=np.expm1(m.predict(Xa[va]))
    return np.clip(pr,0,None)
M,OOF=[],{}
for prot,col in (("opstina","mun"),("regija8","state")):
    for s in SEMENA:
        fl=list(GroupKFold(n_splits=5,shuffle=True,random_state=s).split(t,groups=t[col]))
        pr=oof(ATR,fl,s); OOF.setdefault(prot,[]).append(pr)
        y=t["pop"].to_numpy(); poz=y>0
        M.append({"protocol":prot,"seed":s,"r2_log":r2_score(np.log1p(y),np.log1p(pr)),"medape":np.median(np.abs(pr[poz]-y[poz])/y[poz]),"total_ratio":pr.sum()/y.sum()})
M=pd.DataFrame(M); print(M.groupby("protocol")[["r2_log","medape","total_ratio"]].agg(["mean","std"]).round(3).to_string())
dep=((t.pop11>0)&(t.pop21>0)).to_numpy(); d=t[dep].reset_index(drop=True)
rows=[]; rng=np.random.default_rng(0); O=[]; Bt=[]
for prot,ps in OOF.items():
    pr=np.mean(ps,axis=0)[dep]; r=pr/d.pop21.to_numpy(float)
    for ch in ("c0111","c1121"):
        b=pd.cut(d[ch],GR,right=False,labels=OZ)
        for o in OZ:
            m=(b==o).to_numpy(); rows.append({"protocol":prot,"change":ch,"bin":o,"n":int(m.sum()),"median_ratio":np.median(r[m]) if m.any() else np.nan,"share_over_1.5":np.mean(r[m]>1.5) if m.any() else np.nan})
    g0=d.assign(ratio=r); g0=g0[g0.ratio>0].copy()
    g0["lr"]=np.log(g0.ratio); g0["lp"]=np.log(g0.pop11); g0["lb"]=np.log(g0.raw_n_buildings.clip(lower=1)); g0["la"]=np.log(g0.raw_area_km2)
    g0["c0111_clip"]=g0.c0111.clip(-0.6,1.0); g0["c0111_rank"]=rankdata(g0.c0111.fillna(np.inf))/len(g0)
    g0.loc[g0.c0111.isna(),"c0111_rank"]=np.nan
    for ch in ("c0111_rank","c0111_clip","c0111"):
        for ctrl in (False,True):
            x=[ch]+(["lp","lb","la"] if ctrl else []); g=g0.dropna(subset=x+["lr"]); g=g[np.isfinite(g[x]).all(axis=1)]
            res=sm.OLS(g.lr,sm.add_constant(g[x])).fit(cov_type="cluster",cov_kwds={"groups":g.mun.to_numpy()})
            O.append({"protocol":prot,"change":ch,"controls":ctrl,"n":len(g),"coef":res.params[ch],"se":res.bse[ch],"p":res.pvalues[ch]})
    dd=d.assign(ratio=r); dd["sc"]=pd.cut(dd.pop11,SE,right=False,labels=SL)
    for s,g in dd.groupby("sc",observed=False):
        a=g.ratio[g.c0111<DEP].to_numpy(); bb=g.ratio[g.c0111>STAB].to_numpy(); rr={"protocol":prot,"size_class":s,"n_depop":len(a),"n_stable":len(bb)}
        if len(a)>=5 and len(bb)>=5:
            bs=[np.median(rng.choice(a,len(a)))-np.median(rng.choice(bb,len(bb))) for _ in range(NB)]
            rr|={"median_depop":np.median(a),"median_stable":np.median(bb),"diff":np.median(a)-np.median(bb),"ci_lo":np.percentile(bs,2.5),"ci_hi":np.percentile(bs,97.5)}
        Bt.append(rr)
R=pd.DataFrame(rows); O=pd.DataFrame(O); Bt=pd.DataFrame(Bt)
pd.set_option("display.width",250)
for ch in ("c0111","c1121"):
    s=R[R.change==ch]; print(f"\nmedijana procena/popis po korpi {ch} (n: {s.drop_duplicates('bin').n.tolist()})")
    print(s.pivot_table(index="protocol",columns="bin",values="median_ratio",sort=False)[OZ].round(2).to_string())
print("\nOLS log(odnos) ~ promena 1994-2002 (+ log pop2002, log zgrada, log povrsina), klaster opstina"); print(O.round(4).to_string())
print("\njaz unutar klase pop 2002: prazneca (<-30%) minus stabilna (>-10%)"); print(Bt.round(3).to_string())
# gradovi
big=d.pop21>=50000
for prot,ps in OOF.items():
    pr=np.mean(ps,axis=0)[dep]
    print(f"\n{prot}: naselja >=50k ({int(big.sum())}) zbir procena/popis {pr[big].sum()/d.pop21[big].sum():.3f}")
    print(pd.DataFrame({"naselje":d.naselje[big],"pop21":d.pop21[big],"ratio":(pr[big]/d.pop21[big]).round(3)}).to_string(index=False))
for nm,df in (("metrike",M),("korpe",R),("ols",O),("bootstrap",Bt)): df.to_csv(f"{OUT}/{TAG}_{nm}.csv",index=False)
o=t[["nkey","zup","jls","naselje","pop01","pop11","pop21","raw_n_buildings","raw_area_km2"]].copy()
for prot,ps in OOF.items(): o[f"gbm__{prot}"]=np.mean(ps,axis=0)
o.to_parquet(f"{OUT}/{TAG}_oof.parquet",index=False)
