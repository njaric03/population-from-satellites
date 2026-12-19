# Extra checks on saved seed-mean OOF: OLS with bounded change (heavy right tail), size x trend
# table, worst bin per state.
import sys, numpy as np, pandas as pd, statsmodels.api as sm
import os; OUT = os.environ.get("ODIR", "data/mexico/out"); TAG = sys.argv[1]; NAME = sys.argv[2]
G = [-np.inf,-0.4,-0.3,-0.2,-0.1,0.0,np.inf]; L = ["< -40%","-40..-30%","-30..-20%","-20..-10%","-10..0%",">= 0%"]
SE = [0,100,250,500,1000,5000,np.inf]; SL = ["<100","100-250","250-500","500-1000","1000-5000",">5000"]
o = pd.read_parquet(f"{OUT}/{TAG}_{NAME}_oof.parquet")
o = o[(o.pop_2010 > 0) & (o.pop_2020 > 0)].copy()
o["c0010"] = np.where(o.pop_2000 > 0, o.pop_2010/o.pop_2000 - 1, np.nan)
o["c1020"] = o.pop_2020/o.pop_2010 - 1
o["g0010"] = np.log(o.pop_2010/o.pop_2000.where(o.pop_2000 > 0))
for est in ["gbm_footprints"]:
    for prot in ["municipality","state"]:
        r = o[f"{est}__{prot}"]/o.pop_2020; d = o.assign(lr=np.log(r.where(r > 0)))
        d["lp"] = np.log(d.pop_2010); d["lb"] = np.log(d.raw_n_buildings.clip(lower=1)); d["la"] = np.log(d.raw_area_km2)
        d["c0010_clip"] = d.c0010.clip(-0.6, 1.0); d["c1020_clip"] = d.c1020.clip(-0.6, 1.0)
        for ch in ["c0010_clip","g0010","c1020_clip"]:
            for ctrl in (False, True):
                x = [ch] + (["lp","lb","la"] if ctrl else [])
                g = d.dropna(subset=x+["lr"]); g = g[np.isfinite(g[x]).all(axis=1)]
                res = sm.OLS(g.lr, sm.add_constant(g[x])).fit(cov_type="cluster", cov_kwds={"groups": g.mun})
                print(f"{prot:12s} {ch:11s} controls={ctrl!s:5s} n={len(g)} coef={res.params[ch]:+.3f} se={res.bse[ch]:.3f} p={res.pvalues[ch]:.4f}")
        if prot == "municipality":
            d["sc"] = pd.cut(d.pop_2010, SE, right=False, labels=SL); d["tb"] = pd.cut(d.c0010, G, right=False, labels=L)
            print("\nmedian ratio, size 2010 x trend 2000-10 (n)")
            print(d.groupby(["sc","tb"], observed=False).apply(lambda g: f"{np.median(r[g.index]):.2f} ({len(g)})" if len(g) else "-", include_groups=False).unstack().to_string())
            print("\nworst bin per state:")
            for s, g in d.groupby("state"):
                w = g[g.c0010 < -0.4]
                print(f"  state {s}: n={len(w)} median ratio {np.median(r[w.index]):.2f} | stable(>-10%) {np.median(r[g[g.c0010 > -0.1].index]):.2f}")
    # city test and per-state summary table
    p = o[f"{est}__municipality"]; r = p/o.pop_2020
    for lo, hi in [(5000, 50000), (50000, 300000), (300000, 1e9)]:
        m = o.pop_2020.between(lo, hi - 1)
        print(f"cities pop {lo}-{hi}: n={m.sum()} median ratio {np.median(r[m]):.2f} sum pred/sum census {p[m].sum()/o.pop_2020[m].sum():.2f}")
    rows = []
    for s, g in o.groupby("state"):
        w = g[g.c0010 < -0.4]; st = g[g.c0010 > -0.1]
        rows.append({"state": s, "n": len(g), "n_worst": len(w), "worst": np.median(r[w.index]) if len(w) else np.nan, "stable": np.median(r[st.index])})
    S = pd.DataFrame(rows); S.to_csv(f"{OUT}/{TAG}_{NAME}_worst_by_state.csv", index=False)
    v = S[S.n_worst >= 20]
    print(f"states with >=20 in worst bin: {len(v)}; worst-bin median ratio range {v.worst.min():.2f}-{v.worst.max():.2f}; states >=1.15: {(v.worst>=1.15).sum()}")
    print(S.round(2).to_string())
