import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals import evaluate as ev
from scripts.signals.common import KEY

# R1: is the depopulation over-estimate a size effect? Runs the reference protocol
# (depopulation_bias: same table, filters, seeded GroupKFold, GBM config), keeps the
# out-of-fold predictions averaged over the 5 seeds, and tabulates the predicted/census
# ratio by prior size class x prior trend, OLS with size controls, deciles of prediction
# and truth, and a within-size-class bootstrap of depopulating vs stable.

OUT = config.SIGNALS2_OUT
SIZE_EDGES = [0, 100, 250, 500, 1000, 5000, np.inf]
SIZE_LABELS = ["<100", "100-250", "250-500", "500-1000", "1000-5000", ">5000"]
SMALL_N = 20
N_BOOT = 2000
DEP_CUT, STABLE_CUT = -0.30, -0.10


def models() -> list[tuple[str, list[str]]]:
    t_cols = set(ev.GHSL_STATIC + ev.GHSL_GROWTH + ev.NL_LEVEL + ev.NL_TREND + ev.S2)
    groups = dict(ev.feature_groups(t_cols))
    return [("gbm_footprints", db.ATRIBUTI),
            ("gbm_footprints_ghsl_static", db.ATRIBUTI + groups["ghsl_static"]),
            ("gbm_footprints_all_signals", db.ATRIBUTI + groups["all_signals"]),
            ("UB_gbm_footprints_dw_occupied", db.ATRIBUTI + ["log_dw_occupied"])]


def load() -> tuple[pd.DataFrame, np.ndarray]:
    # Reference table + signal features + raw (not log) size columns for the OLS controls.
    t, _ = ev.load_table()
    fp = pd.read_parquet(config.NASELJE_FOOTPRINTS)[[KEY, "n_buildings", "area_km2"]]
    fp = fp.rename(columns={"n_buildings": "raw_n_buildings", "area_km2": "raw_area_km2"})
    t = t.merge(fp, on=KEY, how="left", validate="one_to_one")
    dep = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    return t, dep


def run_oof(t: pd.DataFrame, dep: np.ndarray, specs, make=None) -> tuple[dict, list]:
    # Returns {(name, protocol): seed-mean OOF} and the reference tidy rows (per seed).
    oof, rows = {}, []
    for protocol, group_col in db.PROTOKOLI.items():
        for seed in db.SEMENA:
            folds = db.seeded_folds(t, group_col, seed)
            for name, inputs in specs:
                pred = (db.oof_predict(t, inputs, folds, seed) if make is None
                        else make(name, t, inputs, folds, seed))
                oof.setdefault((name, protocol), []).append(pred)
                rows.extend({"estimator": name, "deployable": not name.startswith("UB"),
                             "protocol": protocol, "seed": seed, **r}
                            for r in db.evaluate(t, dep, pred))
            print(f"{protocol} seed {seed} done", flush=True)
    return {k: np.mean(v, axis=0) for k, v in oof.items()}, rows


def bins(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["size_class"] = pd.cut(d.pop_2011, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    d["trend_bin"] = pd.cut(d.change_2002_2011, db.GRANICE, right=False, labels=db.OZNAKE)
    return d


def table_a(d: pd.DataFrame, est: str, protocol: str) -> list[dict]:
    rows = []
    for (s, b), g in d.groupby(["size_class", "trend_bin"], observed=False):
        n = len(g)
        rows.append({"estimator": est, "protocol": protocol, "size_class": s, "trend_bin": b,
                     "n": n, "median_ratio": np.median(g.ratio) if n else np.nan,
                     "small_n": n < SMALL_N})
    for s, g in d.groupby("size_class", observed=False):   # margins
        rows.append({"estimator": est, "protocol": protocol, "size_class": s, "trend_bin": "all",
                     "n": len(g), "median_ratio": np.median(g.ratio) if len(g) else np.nan,
                     "small_n": len(g) < SMALL_N})
    for b, g in d.groupby("trend_bin", observed=False):
        rows.append({"estimator": est, "protocol": protocol, "size_class": "all", "trend_bin": b,
                     "n": len(g), "median_ratio": np.median(g.ratio) if len(g) else np.nan,
                     "small_n": len(g) < SMALL_N})
    return rows


def table_b(d: pd.DataFrame, est: str, protocol: str) -> list[dict]:
    rows = []
    d = d[d.ratio > 0].copy()
    d["log_ratio"] = np.log(d.ratio)
    d["log_pop_2011"] = np.log(d.pop_2011)
    d["log_n_buildings"] = np.log(d.raw_n_buildings.clip(lower=1))
    d["log_area"] = np.log(d.raw_area_km2)
    controls = ["log_pop_2011", "log_n_buildings", "log_area"]
    for subset, m in (("all", np.ones(len(d), bool)), ("pop_2011_ge_100", d.pop_2011 >= 100)):
        for change in ("change_2002_2011", "change_2011_2022"):
            for ctrl in (False, True):
                x_cols = [change] + (controls if ctrl else [])
                g = d[m].dropna(subset=x_cols + ["log_ratio"])
                g = g[np.isfinite(g[x_cols]).all(axis=1)]
                res = sm.OLS(g.log_ratio, sm.add_constant(g[x_cols])).fit(
                    cov_type="cluster", cov_kwds={"groups": g.opstina_maticni_broj.to_numpy()})
                rows.append({"estimator": est, "protocol": protocol, "subset": subset,
                             "change_var": change, "controls": ctrl, "n": len(g),
                             "n_clusters": g.opstina_maticni_broj.nunique(),
                             "coef": res.params[change], "se_cluster": res.bse[change],
                             "p": res.pvalues[change], "r2": res.rsquared,
                             **({f"coef_{c}": res.params[c] for c in controls} if ctrl else {})})
    return rows


def table_c(d: pd.DataFrame, est: str, protocol: str) -> list[dict]:
    rows = []
    for by, col in (("pred_decile", "pred"), ("truth_decile", "pop_2022")):
        q = pd.qcut(d[col].rank(method="first"), 10, labels=False) + 1
        for k, g in d.groupby(q):
            rows.append({"estimator": est, "protocol": protocol, "by": by, "decile": int(k),
                         "n": len(g), "min": g[col].min(), "max": g[col].max(),
                         "median_ratio": np.median(g.ratio), "mean_log_ratio": np.log(g.ratio[g.ratio > 0]).mean(),
                         "median_change_2002_2011": g.change_2002_2011.median(),
                         "share_change_2002_2011_lt_m40": (g.change_2002_2011 < -0.4).mean()})
    return rows


def table_d(d: pd.DataFrame, est: str, protocol: str, rng) -> list[dict]:
    rows = []
    for s, g in d.groupby("size_class", observed=False):
        a = g.ratio[g.change_2002_2011 < DEP_CUT].to_numpy()
        b = g.ratio[g.change_2002_2011 > STABLE_CUT].to_numpy()
        r = {"estimator": est, "protocol": protocol, "size_class": s, "n_depop": len(a),
             "n_stable": len(b)}
        if len(a) >= 5 and len(b) >= 5:
            diff = np.median(a) - np.median(b)
            boot = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))
                    for _ in range(N_BOOT)]
            r |= {"median_depop": np.median(a), "median_stable": np.median(b), "diff": diff,
                  "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)}
        rows.append(r)
    return rows


def heatmap(a: pd.DataFrame, path: Path) -> None:
    ests = ["gbm_footprints", "gbm_footprints_ghsl_static"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), gridspec_kw={"hspace": 0.45})
    for i, est in enumerate(ests):
        for j, protocol in enumerate(db.PROTOKOLI):
            ax = axes[i, j]
            s = a[(a.estimator == est) & (a.protocol == protocol)
                  & (a.size_class != "all") & (a.trend_bin != "all")]
            m = s.pivot(index="size_class", columns="trend_bin", values="median_ratio")
            n = s.pivot(index="size_class", columns="trend_bin", values="n")
            m, n = m.reindex(SIZE_LABELS)[db.OZNAKE], n.reindex(SIZE_LABELS)[db.OZNAKE]
            im = ax.imshow(np.log2(m.to_numpy(float)), cmap="RdBu_r", vmin=-1, vmax=1)
            for y in range(m.shape[0]):
                for x in range(m.shape[1]):
                    v, k = m.iat[y, x], n.iat[y, x]
                    if k == 0:
                        continue
                    txt = f"{v:.2f}\nn={int(k)}" + ("*" if k < SMALL_N else "")
                    ax.text(x, y, txt, ha="center", va="center", fontsize=7,
                            color="gray" if k < SMALL_N else "black")
            ax.set_xticks(range(len(db.OZNAKE)), db.OZNAKE, fontsize=8, rotation=30)
            ax.set_yticks(range(len(SIZE_LABELS)), SIZE_LABELS, fontsize=8)
            ax.set_xlabel("change 2002 to 2011")
            ax.set_ylabel("population 2011")
            ax.set_title(f"{est}, GroupKFold by {protocol}", fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.6)
    cb.set_label("median predicted / census 2022 (log2 colour, text = ratio)")
    fig.suptitle("Median ratio by prior size x prior trend (OOF mean of 5 seeds; * n < 20)")
    fig.savefig(path, dpi=150)
    print("WROTE", path)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config.ensure_dirs(OUT)
    t, dep = load()
    print(f"settlements {len(t)} | depopulation subset {int(dep.sum())}")
    specs = models()
    oof, rows = run_oof(t, dep, specs)
    oof[("ghs_2022_interp", "none")] = t["ghs_2022_interp"].to_numpy("float64")
    rows.extend({"estimator": "ghs_2022_interp", "deployable": True, "protocol": "none",
                 "seed": -1, **r} for r in db.evaluate(t, dep, oof[("ghs_2022_interp", "none")]))

    # reproduction check against the reference (mean over seeds of per-seed stats)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "r1_reference_rows_per_seed.csv", index=False, float_format="%.5f")
    tidy = db.summarize(per_seed.drop(columns="seed").to_dict("records"))
    tidy.to_csv(OUT / "r1_reference_tidy.csv", index=False, float_format="%.4f")
    chk = tidy[((tidy.stat == "oof_r2_log") & (tidy.analysis == "metrics"))
               | ((tidy.analysis == "ratio_by_change_2002_2011") & (tidy.subset == "all")
                  & (tidy.bin == "< -40%") & (tidy.stat == "median_ratio"))]
    print("\nreproduction check:\n", chk[["estimator", "protocol", "analysis", "stat", "mean",
                                          "std", "n"]].to_string())

    o = pd.DataFrame({KEY: t[KEY]})
    for (name, protocol), p in oof.items():
        o[f"{name}__{protocol}"] = p
    o.to_csv(OUT / "r1_oof_seed_mean.csv", index=False, float_format="%.3f")

    base = t[dep].reset_index(drop=True)
    rng = np.random.default_rng(0)
    A, B, C, D = [], [], [], []
    for (name, protocol), p in oof.items():
        d = bins(base.assign(pred=p[dep], ratio=p[dep] / base.pop_2022.to_numpy("float64")))
        A += table_a(d, name, protocol)
        B += table_b(d, name, protocol)
        C += table_c(d, name, protocol)
        D += table_d(d, name, protocol, rng)
        # worst bin on the seed-mean OOF, for comparison with the per-seed mean above
        w = d[d.trend_bin == "< -40%"]
        print(f"{name:32s} {protocol:8s} worst bin (seed-mean OOF) median {np.median(w.ratio):.3f} n {len(w)}")
    for nm, rr in (("a_size_x_trend", A), ("b_ols", B), ("c_deciles", C), ("d_rtm_bootstrap", D)):
        pd.DataFrame(rr).to_csv(OUT / f"r1{nm}.csv", index=False, float_format="%.4f")
        print("WROTE", OUT / f"r1{nm}.csv")
    heatmap(pd.DataFrame(A), OUT / "r1a_size_x_trend.png")



if __name__ == "__main__":
    main()
