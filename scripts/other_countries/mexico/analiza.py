# Mexico replication of analysis.depopulation_bias + signals.size_confound protocol.
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

OUT = "data/mexico/out"
STATES = (sys.argv[1].split(",") if sys.argv[1] != "all" else [f"{i:02d}" for i in range(1, 33)]) if len(sys.argv) > 1 else ["32","10","16","20"]
TAG = sys.argv[2] if len(sys.argv) > 2 else "st4"
SEMENA = [0,1,2,3,4]
CFG = {"max_iter": 400, "learning_rate": 0.05, "max_depth": 6, "l2_regularization": 1.0}
FP_LOG = ["n_buildings","roof_area_m2","mean_bsize","median_bsize","std_bsize","p90_bsize",
          "mean_nn_dist","median_nn_dist","mean_n_50m","building_density","area_km2"]
FP_LIN = ["mean_compact","udeo_velikih","built_fraction"]
ATR = FP_LOG + FP_LIN
GRANICE = [-np.inf,-0.4,-0.3,-0.2,-0.1,0.0,np.inf]
OZNAKE = ["< -40%","-40..-30%","-30..-20%","-20..-10%","-10..0%",">= 0%"]
SIZE_EDGES = [0,100,250,500,1000,5000,np.inf]
SIZE_LABELS = ["<100","100-250","250-500","500-1000","1000-5000",">5000"]
DEP_CUT, STABLE_CUT, N_BOOT = -0.30, -0.10, 2000

def load(geoms):
    import os; FD = os.environ.get("FEAT", OUT)
    f = pd.concat([pd.read_parquet(f"{FD}/feat_{s}.parquet") for s in STATES], ignore_index=True)
    f = f[f.geom.isin(geoms)]
    p = pd.read_parquet(f"{OUT}/iter_panel.parquet")
    t = f.merge(p, on="key", how="inner", validate="one_to_one")
    print(f"features {len(f)} | joined ITER 2020 {len(t)}", flush=True)
    for c in ["n_buildings","roof_area_m2"]: t[c] = t[c].fillna(0)
    for c in ["mean_bsize","median_bsize","std_bsize","p90_bsize","mean_nn_dist","median_nn_dist","mean_n_50m","mean_compact","udeo_velikih"]:
        t[c] = t[c].fillna(0)
    t["building_density"] = t.n_buildings / t.area_km2.clip(lower=1e-6)
    t["built_fraction"] = (t.roof_area_m2 / (t.area_km2*1e6).clip(lower=1)).clip(0,1)
    t["raw_n_buildings"], t["raw_area_km2"] = t.n_buildings, t.area_km2
    for c in FP_LOG: t[c] = np.log1p(t[c].clip(lower=0))
    t["pop"] = t.pop_2020.astype(float)
    t["ylog"] = np.log1p(t["pop"])
    t["mun"] = t.ENTIDAD*1000 + t.MUN
    t["state"] = t.ENTIDAD
    t["change_2010_2020"] = t.pop_2020/t.pop_2010 - 1
    t["change_2000_2010"] = t.pop_2010/t.pop_2000 - 1
    t.loc[~(t.pop_2010 > 0), "change_2010_2020"] = np.nan
    t.loc[~(t.pop_2000 > 0), "change_2000_2010"] = np.nan
    t["log_occ"] = np.log1p(t.TVIVHAB)          # inhabited dwellings: upper bound (census side)
    t["log_vivtot"] = np.log1p(t.VIVTOT)        # dwelling stock incl. empty
    t["share_des"] = t.VIVPAR_DES / t.VIVTOT.replace(0, np.nan)
    t["share_ut"] = t.VIVPAR_UT / t.VIVTOT.replace(0, np.nan)
    return t.reset_index(drop=True)

def folds(t, col, seed):
    k = min(5, t[col].nunique())
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(t, groups=t[col]))

def oof(t, X, fl, seed):
    pred = np.full(len(t), np.nan); Xa = t[X].to_numpy("float64"); y = t.ylog.to_numpy()
    for tr, va in fl:
        m = HistGradientBoostingRegressor(**CFG, random_state=seed).fit(Xa[tr], y[tr])
        pred[va] = np.expm1(m.predict(Xa[va]))
    return np.clip(pred, 0, None)

def metrics(t, pred):
    y = t["pop"].to_numpy(); poz = y > 0
    return {"r2_log": r2_score(np.log1p(y), np.log1p(pred)),
            "medape": float(np.median(np.abs(pred[poz]-y[poz])/y[poz])),
            "total_ratio": pred.sum()/y.sum()}

def ratio_rows(d, pred):
    r = pred / d.pop_2020.to_numpy(float); rows = []
    for ch in ("change_2000_2010","change_2010_2020"):
        b = pd.cut(d[ch], GRANICE, right=False, labels=OZNAKE)
        for o in OZNAKE:
            m = (b == o).to_numpy()
            rows.append({"change": ch, "bin": o, "n": int(m.sum()),
                         "median_ratio": np.median(r[m]) if m.any() else np.nan,
                         "share_over_1.5": np.mean(r[m] > 1.5) if m.any() else np.nan})
    return rows

def size_tables(d, pred, est, prot, rng):
    d = d.assign(pred=pred, ratio=pred/d.pop_2020.to_numpy(float))
    d["size_class"] = pd.cut(d.pop_2010, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    ols, boot = [], []
    g0 = d[(d.ratio > 0)].copy()
    g0["log_ratio"] = np.log(g0.ratio); g0["log_pop_2010"] = np.log(g0.pop_2010)
    g0["log_n_buildings"] = np.log(g0.raw_n_buildings.clip(lower=1)); g0["log_area"] = np.log(g0.raw_area_km2)
    ctrls = ["log_pop_2010","log_n_buildings","log_area"]
    g0["rank_2000_2010"] = g0.change_2000_2010.rank(pct=True); g0["rank_2010_2020"] = g0.change_2010_2020.rank(pct=True)
    g0["clip_2000_2010"] = g0.change_2000_2010.clip(-0.6, 1.0)
    for ch in ("rank_2000_2010","clip_2000_2010","change_2000_2010","rank_2010_2020"):
        for ctrl in (False, True):
            x = [ch] + (ctrls if ctrl else [])
            g = g0.dropna(subset=x+["log_ratio"]); g = g[np.isfinite(g[x]).all(axis=1)]
            res = sm.OLS(g.log_ratio, sm.add_constant(g[x])).fit(cov_type="cluster", cov_kwds={"groups": g.mun.to_numpy()})
            ols.append({"estimator": est, "protocol": prot, "change": ch, "controls": ctrl, "n": len(g),
                        "coef": res.params[ch], "se": res.bse[ch], "p": res.pvalues[ch]})
    for s, g in d.groupby("size_class", observed=False):
        a = g.ratio[g.change_2000_2010 < DEP_CUT].to_numpy(); b = g.ratio[g.change_2000_2010 > STABLE_CUT].to_numpy()
        r = {"estimator": est, "protocol": prot, "size_class": s, "n_depop": len(a), "n_stable": len(b)}
        if len(a) >= 5 and len(b) >= 5:
            bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(N_BOOT)]
            r |= {"median_depop": np.median(a), "median_stable": np.median(b), "diff": np.median(a)-np.median(b),
                  "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)}
        boot.append(r)
    return ols, boot

def run(geoms, name):
    t = load(geoms)
    dep = ((t.pop_2010 > 0) & (t.pop_2020 > 0)).to_numpy()
    print(f"[{name}] localities {len(t)} | municipalities {t.mun.nunique()} | states {t.state.nunique()} | dep subset {dep.sum()} | with 2000-2010 trend {(dep & t.change_2000_2010.notna()).sum()}")
    print(" pop2020 quantiles", t.pop_2020.quantile([.1,.25,.5,.75,.9]).round(0).tolist(), "| zero buildings", int((t.raw_n_buildings==0).sum()))
    models = [("gbm_footprints", ATR), ("UB_gbm_footprints_occupied_dw", ATR+["log_occ"]),
              ("gbm_footprints_dwelling_stock", ATR+["log_vivtot"])]
    M, R, OOF = [], [], {}
    for prot, col in (("municipality","mun"), ("state","state")):
        for seed in SEMENA:
            fl = folds(t, col, seed)
            for est, X in models:
                p = oof(t, X, fl, seed)
                OOF.setdefault((est, prot), []).append(p)
                M.append({"estimator": est, "protocol": prot, "seed": seed, **metrics(t, p)})
                R += [{"estimator": est, "protocol": prot, "seed": seed, **r} for r in ratio_rows(t[dep], p[dep])]
    M, R = pd.DataFrame(M), pd.DataFrame(R)
    Ms = M.groupby(["estimator","protocol"]).agg(["mean","std"]).drop(columns="seed")
    Rs = R.groupby(["estimator","protocol","change","bin"], sort=False).agg(n=("n","first"), median_ratio=("median_ratio","mean"),
            sd=("median_ratio","std"), share_over_15=("share_over_1.5","mean")).reset_index()
    pd.set_option("display.width", 250)
    print(Ms.round(3).to_string())
    for ch in ("change_2000_2010","change_2010_2020"):
        s = Rs[Rs.change == ch]
        tab = s.pivot_table(index=["estimator","protocol"], columns="bin", values="median_ratio", sort=False)[OZNAKE]
        n = s.drop_duplicates("bin").set_index("bin").n.reindex(OZNAKE).tolist()
        print(f"\nmedian ratio by {ch} (n: {n})"); print(tab.round(2).to_string())
    rng = np.random.default_rng(0); O, B = [], []
    d = t[dep].reset_index(drop=True)
    for (est, prot), ps in OOF.items():
        o, b = size_tables(d, np.mean(ps, axis=0)[dep], est, prot, rng); O += o; B += b
    O, B = pd.DataFrame(O), pd.DataFrame(B)
    print("\nOLS log(ratio) ~ change (+ log pop2010, log n_buildings, log area), cluster by municipality")
    print(O.round(4).to_string())
    print("\nwithin size class (pop 2010): depopulating (2000-10 < -30%) minus stable (> -10%), seed-mean OOF")
    print(B[B.estimator=="gbm_footprints"].round(3).to_string())
    # caveats: seasonal & empty dwelling shares by prior-trend bin
    b = pd.cut(d.change_2000_2010, GRANICE, right=False, labels=OZNAKE)
    cav = d.groupby(b, observed=False).agg(n=("key","size"), share_des=("share_des","median"), share_ut=("share_ut","median"),
            masked=("share_des", lambda s: s.isna().mean()), pop2010_med=("pop_2010","median"))
    print("\ncensus dwelling shares by prior trend bin (medians; masked = share with '*' in ITER)"); print(cav.round(3).to_string())
    for nm, df in (("metrics_per_seed", M), ("ratio_bins", Rs), ("ols", O), ("size_bootstrap", B)):
        df.to_csv(f"{OUT}/{TAG}_{name}_{nm}.csv", index=False)
    o = t[["key","state","mun","pop_2000","pop_2010","pop_2020","raw_n_buildings","raw_area_km2","geom"]].copy()
    for (est, prot), ps in OOF.items(): o[f"{est}__{prot}"] = np.mean(ps, axis=0)
    o.to_parquet(f"{OUT}/{TAG}_{name}_oof.parquet", index=False)
    cav.to_csv(f"{OUT}/{TAG}_{name}_dwelling_shares.csv")

if __name__ == "__main__":
    run(["polygon"], "polygon")
    if len(sys.argv) <= 3: run(["polygon","point"], "polygon_point")
