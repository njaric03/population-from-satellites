"""Do AlphaEarth means over building pixels help foundation models beyond geography?

Same rows, folds, seeds and model adapters as tabfm_bench.py / refresh.py; no addresses
and no census inputs. Every (model, set, protocol, seed) prediction is saved at once.

    python aef_zgrade_bench.py probe --model tabpfn
    python aef_zgrade_bench.py run --model tabpfn [--pca fp_geo_m22B ...]
    python aef_zgrade_bench.py summarize
    python aef_zgrade_bench.py export      (seed means per settlement, TabPFN)
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import refresh as r

b, REF = r.b, r.REF
OUT = b.OUT / "aef_zgrade"
FP, GEO = b.FEATURES["footprints"], ["cx", "cy"]
A = [f"m22A_{k:02d}" for k in range(64)]
B = [f"m22B_{k:02d}" for k in range(64)]
NOISE = [f"noise_{k:02d}" for k in range(64)]
FIZ = ["elev_mean", "s2b22_roof_mean", "s2b22_yard_mean", "s2b22_roof_minus_yard",
       "ghs_height_agbh", "ghs_height_anbh"] + GEO
PHYS = b.HERE / "ext" / "fizika_i_ghsl_obs.csv"
OBS = [c for c in pd.read_csv(PHYS, nrows=0).columns if c.startswith("obs_")]
SETS = {"fp": (FP, []), "fp_geo": (FP + GEO, []), "fp_m22A": (FP, A), "fp_m22B": (FP, B),
        "fp_geo_m22B": (FP + GEO, B), "fp_geo_noise": (FP + GEO, NOISE),
        "fp_fiz": (FP + FIZ, []), "fp_fiz_m22B": (FP + FIZ, B),
        "fp_obs": (FP + OBS, []), "fp_obs_m22B": (FP + OBS, B),
        "fp_obs_fiz": (FP + OBS + FIZ, []), "fp_obs_fiz_m22B": (FP + OBS + FIZ, B)}
EXPORT = ["fp", "fp_geo", "fp_geo_m22B", "fp_fiz", "fp_fiz_m22B", "fp_obs_fiz_m22B"]
N_PCA = 32


def data():
    t, dep = b.load_table()
    e = pd.read_parquet(b.HERE / "ext" / "aef_zgrade_2022.parquet")
    n = len(t)
    t = t.merge(e[["naselje_maticni_broj"] + A + B], on="naselje_maticni_broj", how="left",
                validate="one_to_one")
    t = t.merge(pd.read_csv(PHYS), on="naselje_maticni_broj", how="left",
                validate="one_to_one")
    assert t[OBS].notna().all().all()
    g = pd.read_parquet(b.HERE / "naselje_footprints.parquet").set_index("naselje_maticni_broj")
    assert len(t) == n == 4720
    assert np.allclose(t[GEO], g.loc[t.naselje_maticni_broj, GEO])
    return t, dep


def matrices(t, name, seed, tr, va, pca):
    """Training-fold median for missing values; optional PCA of the wide block only."""
    base, wide = SETS[name]
    X = t[base].to_numpy("float64")
    X = np.where(np.isnan(X), np.nanmedian(X[tr], axis=0), X)
    if not wide:
        return X[tr], X[va]
    if wide is NOISE:
        W = np.random.default_rng(10_000 + seed).standard_normal((len(t), len(NOISE)))
    else:
        W = t[wide].to_numpy("float64")
    W = np.where(np.isnan(W), np.nanmedian(W[tr], axis=0), W)
    if pca:
        mu = W[tr].mean(0)
        W = (W - mu) @ np.linalg.svd(W[tr] - mu, full_matrices=False)[2][:N_PCA].T
    X = np.hstack([X, W])
    return X[tr], X[va]


def fit_predict(model, seed, Xtr, ytr, Xva):
    if model == "kumo":
        import tabfm_more as m
        return np.ravel(m.kumo(seed, Xtr, ytr, Xva)[0])
    return np.ravel(b.MODELS[model][0](seed, "cuda").fit(Xtr, ytr).predict(Xva))


def score(t, dep, p):
    pop = t["pop"].to_numpy("float64")
    m = REF["oof_metrics"](pop, p, t)
    q = p / np.where(pop > 0, pop, np.nan)
    c1, c2 = t.change_2002_2011.to_numpy(), t.change_2011_2022.to_numpy()
    return {"r2_log": m["oof_r2_log"], "medape": m["oof_medape"],
            "ratio_loss40_2002_2011": np.median(q[dep & (c1 < -0.4)]),
            "ratio_loss40_2011_2022": np.median(q[dep & (c2 < -0.4)]),
            "ratio_over_50k": np.median(q[pop > 50_000])}


def probe(a):
    import torch
    t, _ = data()
    y = t.ylog.to_numpy()
    tr, va = REF["seeded_folds"](t, REF["PROTOKOLI"]["opstina"], 0)[0]
    for name in a.sets:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        Xtr, Xva = matrices(t, name, 0, tr, va, name in a.pca)
        p = fit_predict(a.model, 0, Xtr, y[tr], Xva)
        print(f"PROBE {a.model} {name} cols={Xtr.shape[1]} s={time.time() - t0:.1f} "
              f"alloc={torch.cuda.max_memory_allocated() / 2**30:.2f} "
              f"reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} "
              f"finite={np.isfinite(p).all()}", flush=True)


def run(a):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    t, dep = data()
    y = t.ylog.to_numpy()
    for prot in a.protocols:
        for seed in a.seeds:
            folds = REF["seeded_folds"](t, REF["PROTOKOLI"][prot], seed)
            for name in a.sets:
                pca = name in a.pca
                label = name + ("_pca32" if pca else "")
                f = OUT / f"{a.model}__{label}__{prot}__{seed}.npy"
                if f.exists():
                    continue
                torch.cuda.reset_peak_memory_stats()
                p, t0 = np.full(len(t), np.nan), time.time()
                for tr, va in folds:
                    Xtr, Xva = matrices(t, name, seed, tr, va, pca)
                    p[va] = np.expm1(fit_predict(a.model, seed, Xtr, y[tr], Xva))
                    torch.cuda.empty_cache()
                p = np.clip(p, 0, None)
                if not np.isfinite(p).all():
                    raise ValueError(f"non-finite predictions: {f.name}")
                np.save(f, p)
                s = score(t, dep, p)
                line = (f"{time.strftime('%F %T')} DONE {a.model} {label} {prot} seed={seed} "
                        f"wall_s={time.time() - t0:.1f} "
                        f"vram={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                        + " ".join(f"{k}={v:.4f}" for k, v in s.items()))
                print(line, flush=True)
                with (OUT / "run_log.txt").open("a", encoding="utf-8") as h:
                    h.write(line + "\n")
    print("RUN_END", a.model, flush=True)


def summarize():
    t, dep = data()
    rows = [dict(zip(("model", "features", "protocol", "seed"), f.stem.split("__")),
                 **score(t, dep, np.load(f))) for f in sorted(OUT.glob("*.npy"))]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "po_semenu.csv", index=False, float_format="%.5f")
    mets = list(d.columns[4:])
    g = d.groupby(["model", "protocol", "features"])[mets].agg(["mean", "std"])
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    g["n_seeds"] = d.groupby(["model", "protocol", "features"]).size()
    g.reset_index().to_csv(OUT / "rezultati.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(g[[c for c in g if c.endswith("_mean")] + ["medape_std", "n_seeds"]].round(4).to_string())
    # Paired by seed: same folds, so differences are within seed. Points of medAPE.
    w = d.pivot_table(index=["model", "protocol", "seed"], columns="features", values="medape") * 100
    pairs = [("fp", "fp_geo"), ("fp", "fp_m22A"), ("fp", "fp_m22B"), ("fp_m22A", "fp_m22B"),
             ("fp_geo", "fp_geo_m22B"), ("fp_geo", "fp_geo_noise"),
             ("fp_fiz", "fp_fiz_m22B"), ("fp_obs", "fp_obs_m22B"),
             ("fp_obs_fiz", "fp_obs_fiz_m22B"), ("fp", "fp_fiz"), ("fp", "fp_obs"),
             ("fp_obs", "fp_obs_fiz"), ("fp_fiz_m22B", "fp_obs_fiz_m22B")]
    out = []
    for x, z in pairs:
        col = next((c for c in (z, z + "_pca32") if c in w), None)
        ref = next((c for c in (x, x + "_pca32") if c in w), None)
        if col and ref:
            q = (w[ref] - w[col]).dropna().groupby(level=[0, 1])
            out.append(pd.DataFrame({"gain_pts": q.mean(), "min": q.min(), "max": q.max(),
                                     "n": q.size()}).assign(pair=f"{ref} -> {col}"))
    o = pd.concat(out).reset_index().sort_values(["model", "protocol"], kind="stable")
    o.to_csv(OUT / "dobici_medape.csv", index=False, float_format="%.3f")
    print(o.round(2).to_string(index=False))


def export():
    t, dep = data()
    d = t[["naselje_maticni_broj", "pop"]].copy()
    d["u_korpama"] = dep
    for prot in REF["PROTOKOLI"]:
        for name in EXPORT:
            d[f"{name}__{prot}"] = np.mean(
                [np.load(OUT / f"tabpfn__{name}__{prot}__{s}.npy") for s in REF["SEMENA"]], axis=0)
    assert len(d) == 4720 and d.notna().all().all()
    d.to_csv(OUT / "predikcije_po_naselju.csv", index=False, float_format="%.3f")
    print(d.shape, OUT / "predikcije_po_naselju.csv")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["probe", "run", "summarize", "export"])
    p.add_argument("--model", choices=["tabpfn", "tabicl", "kumo"])
    p.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    p.add_argument("--pca", nargs="*", default=[])
    p.add_argument("--protocols", nargs="+", default=list(REF["PROTOKOLI"]))
    p.add_argument("--seeds", nargs="+", type=int, default=REF["SEMENA"])
    a = p.parse_args()
    if a.cmd in ("summarize", "export"):
        {"summarize": summarize, "export": export}[a.cmd]()
    else:
        {"probe": probe, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
