# Faza 3: da li ucenje zajedno sa susedom popravi gradove >= 50k van foldova.
# A = samo svoja zemlja; B = svoja + cela druga zemlja (uvek u treningu);
# C = kontrola: svoja + druga zemlja bez njenih naselja >= 20k, dopunjena nasumicnim selima (<20k) do istog broja redova;
# D = svoja + samo gradovi druge zemlje >= 20k.
import sys, re, unicodedata, numpy as np, pandas as pd
VAR=sys.argv[1]  # cetvrti | beograd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
OUT="data/neighbours/out"
CFG={"max_iter":400,"learning_rate":0.05,"max_depth":6,"l2_regularization":1.0}
FP_LOG=["n_buildings","roof_area_m2","mean_bsize","median_bsize","std_bsize","p90_bsize","mean_nn_dist","median_nn_dist","mean_n_50m","building_density","area_km2"]
FP_LIN=["mean_compact","udeo_velikih","built_fraction"]; ATR=FP_LOG+FP_LIN
SEMENA=[0,1,2,3,4]; GRAD, VELIKO = 50000, 20000
def prep(f):
    f=f.copy()
    for c in ATR:
        if c in f and c not in ("building_density","built_fraction","area_km2"): f[c]=f[c].fillna(0)
    f["n_buildings"]=f.n_buildings.fillna(0); f["roof_area_m2"]=f.roof_area_m2.fillna(0)
    f["building_density"]=f.n_buildings/f.area_km2.clip(lower=1e-6)
    f["built_fraction"]=(f.roof_area_m2/(f.area_km2*1e6).clip(lower=1)).clip(0,1)
    for c in FP_LOG: f[c]=np.log1p(f[c].clip(lower=0))
    return f
# Srbija
rf=pd.read_parquet(f"{OUT}/rs_feat.parquet")
s=pd.read_csv("data/signals/naselja_otisci_popis_adrese.csv")[["naselje_maticni_broj","naselje_ime","opstina_maticni_broj","opstina_ime","okrug_sifra","pop"]]
RS=rf.merge(s,left_on="nkey",right_on="naselje_maticni_broj")
RS=pd.DataFrame({"zemlja":"RS","nkey":RS.nkey.astype(str),"naselje":RS.naselje_ime,"opstina":"RS|"+RS.opstina_maticni_broj.astype(str),
                 "visa":"RS|"+RS.okrug_sifra.astype(str),"pop":RS["pop"].astype(float),**{c:RS[c] for c in rf.columns if c not in("nkey",)}})
# Hrvatska
hf=pd.read_parquet(f"{OUT}/hr_feat.parquet"); hp=pd.read_csv("data/neighbours/raw/hr/hr_naselja_final.csv")
HR=hf.merge(hp[["nkey","zup","jls","naselje","pop21"]],on="nkey")
HR=pd.DataFrame({"zemlja":"HR","nkey":HR.nkey.astype(str),"naselje":HR.naselje,"opstina":"HR|"+HR.zup+"|"+HR.jls.fillna("Grad Zagreb").astype(str),
                 "visa":"HR|"+HR.zup,"pop":HR.pop21.astype(float),**{c:HR[c] for c in hf.columns if c not in("nkey",)}})
if VAR=="cetvrti":
    z=pd.read_excel("data/neighbours/raw/hr/popis_2021-stanovnistvo_po_naseljima.xlsx",sheet_name="2.",header=None)
    z=z[(z[2].notna())&(z[3]=="sv.")][[2,5]].rename(columns={2:"ime",5:"pop"})
    kk=lambda s: re.sub(r"[^a-z]","",unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower())
    z["k"]=z.ime.map(kk)
    zf=pd.read_parquet(f"{OUT}/zg_cetvrti_feat.parquet")
    import geopandas as gpd
    zn=gpd.read_parquet("data/neighbours/raw/zg/zg_cetvrti.parquet")[["nkey","JMS_IME"]]; zn["k"]=zn.JMS_IME.map(kk)
    zf=zf.merge(zn,on="nkey").merge(z[["k","pop"]],on="k",validate="one_to_one")
    assert len(zf)==17 and zf["pop"].sum()==767131, (len(zf), zf["pop"].sum())
    ZG=pd.DataFrame({"zemlja":"HR","nkey":zf.nkey,"naselje":"Zagreb četvrt "+zf.JMS_IME,"opstina":"HR|Grad Zagreb|Zagreb","visa":"HR|Grad Zagreb","pop":zf["pop"].astype(float),**{c:zf[c] for c in hf.columns if c not in("nkey",)}})
    HR=pd.concat([HR[HR.visa!="HR|Grad Zagreb"],ZG],ignore_index=True)
if VAR=="beograd":
    bf=pd.read_parquet(f"{OUT}/bg_unija_feat.parquet")
    bgm=RS.naselje.str.startswith("БЕОГРАД (")
    BG=pd.DataFrame({"zemlja":"RS","nkey":"BG_unija","naselje":"БЕОГРАД (ceo, 10 delova)","opstina":"RS|Beograd","visa":"RS|"+RS.visa[bgm].iloc[0].split("|")[1],
        "pop":RS["pop"][bgm].sum(),**{c:bf[c] for c in rf.columns if c not in("nkey",)}})
    print("Beograd delova",int(bgm.sum()),"pop",RS["pop"][bgm].sum())
    RS=pd.concat([RS[~bgm],BG],ignore_index=True)
T=prep(pd.concat([RS,HR],ignore_index=True)); T["ylog"]=np.log1p(T["pop"])
T.to_parquet(f"{OUT}/f3_{VAR}_tabela.parquet",index=False)
print(T.groupby("zemlja").agg(n=("pop","size"),pop=("pop","sum"),gradova=("pop",lambda p:(p>=GRAD).sum())).to_string())
rng=np.random.default_rng(0)
def fit_pred(tr,te,seed):
    m=HistGradientBoostingRegressor(**CFG,random_state=seed).fit(tr[ATR].to_numpy("float64"),tr.ylog.to_numpy())
    return np.clip(np.expm1(m.predict(te[ATR].to_numpy("float64"))),0,None)
rows=[]; folds=[]; preds=[]
for own,oth in (("RS","HR"),("HR","RS")):
    O=T[T.zemlja==own].reset_index(drop=True); X=T[T.zemlja==oth].reset_index(drop=True)
    veliki=X["pop"]>=VELIKO
    for prot in ("opstina","visa"):
        for seed in SEMENA:
            r=np.random.default_rng(seed)
            Xc=pd.concat([X[~veliki], X[~veliki].sample(int(veliki.sum()),replace=False,random_state=seed)],ignore_index=True)
            add={"A_sama":None,"B_plus_sused":X,"C_kontrola_sela":Xc,"D_plus_gradovi_suseda":X[veliki]}
            P={k:np.full(len(O),np.nan) for k in add}
            for fi,(tr,va) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(O,groups=O[prot])):
                folds.append(pd.DataFrame({"zemlja":own,"protokol":prot,"seme":seed,"fold":fi,"nkey":O.nkey.values[va]}))
                for k,x in add.items():
                    tr_=O.iloc[tr] if x is None else pd.concat([O.iloc[tr],x],ignore_index=True)
                    P[k][va]=fit_pred(tr_,O.iloc[va],seed)
            big=(O["pop"]>=GRAD).to_numpy(); y=O["pop"].to_numpy()
            for k,p in P.items():
                rows.append({"zemlja":own,"protokol":prot,"seme":seed,"varijanta":k,"zbir_gradovi":p[big].sum()/y[big].sum(),
                             "medape_sve":np.median(np.abs(p[y>0]-y[y>0])/y[y>0]),"zbir_sve":p.sum()/y.sum()})
                preds.append(pd.DataFrame({"zemlja":own,"protokol":prot,"seme":seed,"varijanta":k,"nkey":O.nkey,"naselje":O.naselje,"pop":y,"pred":p}))
            print(own,prot,seed,{k:round(v["zbir_gradovi"],3) for k,v in pd.DataFrame(rows[-4:]).set_index("varijanta").iterrows()},flush=True)
R=pd.DataFrame(rows); R.to_csv(f"{OUT}/f3_{VAR}_rezultati.csv",index=False)
pd.concat(folds).to_parquet(f"{OUT}/f3_{VAR}_foldovi.parquet",index=False)
PP=pd.concat(preds); PP.to_parquet(f"{OUT}/f3_{VAR}_predikcije.parquet",index=False)
pd.set_option("display.width",250)
print(R.groupby(["zemlja","protokol","varijanta"])[["zbir_gradovi","medape_sve","zbir_sve"]].agg(["mean","std"]).round(3).to_string())
g=PP[PP["pop"]>=GRAD].groupby(["zemlja","naselje","pop","protokol","varijanta"]).pred.mean().reset_index()
g["odnos"]=(g.pred/g["pop"]).round(3)
print(g.pivot_table(index=["zemlja","naselje","pop"],columns=["protokol","varijanta"],values="odnos").round(2).to_string())
