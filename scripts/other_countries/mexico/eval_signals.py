# Adds signal groups to the 14 footprint features, same protocol as analiza.py.
# usage: eval_signals.py ghsl   (all 32 states)   |   eval_signals.py aef   (4 original states)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FEAT", "data/mexico/out/mx")
import numpy as np, pandas as pd, statsmodels.api as sm
MODE = sys.argv[1]
sys.argv = [sys.argv[0], "all" if MODE == "ghsl" else "32,10,16,20", "x", "noplain"]
import analiza as A
A.OUT = "data/mexico/out/mx"
O = "data/mexico/out/mx"

t = A.load(["polygon"])
t["ALTITUD"] = pd.to_numeric(t.ALTITUD, errors="coerce")
groups = {}
if MODE == "ghsl":
    r = pd.read_csv(f"{O}/ghsl_obs_raw.csv")
    t = t.merge(r, on="key", how="left")
    n = t.n.clip(lower=1)
    t["obs_log_s_2018"] = np.log1p(t.s_m2); t["obs_built_cell_share"] = t.n_built/n
    t["obs_built50_cell_share"] = t.n_built50/n; t["obs_mean_frac_built_cells"] = t.s_m2/(100*t.n_built.clip(lower=1))
    t["obs_s_per_roof"] = t.s_m2/(np.expm1(t.roof_area_m2) + 1); t["obs_nres_share"] = t.n_nres/t.n_built.clip(lower=1)
    G = ["obs_log_s_2018","obs_built_cell_share","obs_built50_cell_share","obs_mean_frac_built_cells","obs_s_per_roof","obs_nres_share"]
    groups = {"ghsl_obs": G}
    k_noise = len(G)
else:
    f = pd.read_parquet(f"{O}/aef/aef_features_4drzave.parquet")
    t = t.merge(f, on="key", how="left")
    P = [f"aefP_{j:02d}" for j in range(64)]; Bc = [f"aefB_{j:02d}" for j in range(64)]
    geo = ["lon", "lat", "ALTITUD"]
    print("aef coverage: poly", t[P[0]].notna().mean().round(4), "bld", t[Bc[0]].notna().mean().round(4))
    groups = {"geo": geo, "aef_poly": P, "aef_bld": Bc, "geo_aef_poly": geo + P, "geo_aef_bld": geo + Bc}
    k_noise = 64
t = t.reset_index(drop=True)
dep = ((t.pop_2010 > 0) & (t.pop_2020 > 0)).to_numpy()
models = [("footprints", A.ATR)] + [(f"fp+{g}", A.ATR + c) for g, c in groups.items()] + [(f"fp+noise{k_noise}", k_noise)]
rows, OOF = [], {}
for prot, col in (("municipality", "mun"), ("state", "state")):
    for seed in A.SEMENA:
        fl = A.folds(t, col, seed)
        rng = np.random.default_rng(1000 + seed)
        noise = [f"noise_{i:02d}" for i in range(k_noise)]
        t[noise] = rng.standard_normal((len(t), k_noise))
        for name, X in models:
            X = A.ATR + noise if isinstance(X, int) else X
            p = A.oof(t, X, fl, seed)
            OOF.setdefault((name, prot), []).append(p)
            m = A.metrics(t, p)
            rr = A.ratio_rows(t[dep], p[dep])
            worst = [x for x in rr if x["change"] == "change_2000_2010" and x["bin"] == "< -40%"][0]["median_ratio"]
            rows.append({"model": name, "protocol": prot, "seed": seed, **m, "worst_bin": worst})
        print(prot, seed, "done", flush=True)
R = pd.DataFrame(rows)
S = R.groupby(["model", "protocol"], sort=False)[["r2_log", "medape", "worst_bin"]].agg(["mean", "std"]).round(4)
pd.set_option("display.width", 200)
print(S.to_string())
# size control on seed-mean OOF: rank OLS with controls and within-class gap (<100, 100-250)
d0 = t[dep].reset_index(drop=True)
out = []
rng = np.random.default_rng(0)
for (name, prot), ps in OOF.items():
    p = np.mean(ps, axis=0)[dep]
    o, b = A.size_tables(d0, p, name, prot, rng)
    o = pd.DataFrame(o); b = pd.DataFrame(b)
    rk = o[(o.change == "rank_2000_2010") & o.controls].iloc[0]
    rec = {"model": name, "protocol": prot, "rank_coef_ctrl": rk.coef, "p": rk.p}
    for sc in ["<100", "100-250", "250-500"]:
        x = b[b.size_class == sc].iloc[0]
        rec[f"gap_{sc}"] = x.get("diff"); rec[f"ci_{sc}"] = f"[{x.get('ci_lo'):.2f}; {x.get('ci_hi'):.2f}]"
    out.append(rec)
C = pd.DataFrame(out)
print(C.round(3).to_string())
R.to_csv(f"{O}/signals_{MODE}_per_seed.csv", index=False); S.to_csv(f"{O}/signals_{MODE}_summary.csv"); C.to_csv(f"{O}/signals_{MODE}_size_control.csv", index=False)
