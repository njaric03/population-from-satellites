import sys
import time
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals import ghsl_observed as go
from scripts.signals.common import KEY

# Census update scenario: the 2011 census is known for every settlement, estimate 2022.
# R0 reproduces the label-using models, T1 naive baselines, T2 partial census learning
# curve, T3 temporal transfer with no 2022 labels, T4 error by size class.
# Rows: reference depopulation subset (no 2011 boycott, pop_2011 > 0, pop_2022 > 0).

OUT = config.SIGNALS5_OUT
GHSL_RAW = config.SIGNALS_OUT / "ghsl_zonal_raw.csv"
OBS_RAW = config.SIGNALS2_OUT / "r3_ghsl_observed_raw.csv"

# census reference dates: 1991-03-31, 2002-03-31, 2011-09-30, 2022-09-30
YEARS_91_02, YEARS_02_11, YEARS_11_22 = 11.0, 9.5, 11.0
SEEDS = db.SEMENA
PROTOCOLS = db.PROTOKOLI
SIZE_EDGES = [0, 100, 250, 500, 1000, 5000, np.inf]
SIZE_LABELS = ["<100", "100-250", "250-500", "500-1000", "1000-5000", ">5000"]
WORST = -0.4
EPS = 1.0

FP = db.ATRIBUTI
ADDR = db.ADRESE
FEATURE_SETS = {
    "i_pop2011": ["lp2011"],
    "ii_pop2011_trend": ["lp2011", "trend_0211"],
    "iii_ii_fp_addr": ["lp2011", "trend_0211"] + FP + ADDR,
    "iv_iii_ghsl2018": None,   # filled after GHSL columns are known
    "v_fp_addr_ghsl_nocensus": None,
}
LEARNERS = ["ridge", "hgb_default"]
T2_FRACTIONS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80]
T2_DRAWS = 10
T2_DISTRICTS = [1, 3, 5]


def log(*a):
    print(*a, flush=True)


def make_learner(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if name == "hgb_default":
        return HistGradientBoostingRegressor(random_state=seed)
    if name == "hgb_reference":
        return HistGradientBoostingRegressor(**db.CFG_GBM, random_state=seed)
    raise ValueError(name)


def load() -> tuple[pd.DataFrame, np.ndarray]:
    t = db.build_key_table().dropna(subset=FP).reset_index(drop=True)
    obs = go.build_features(pd.read_csv(OBS_RAW).set_index(KEY))
    obs["obs_s_per_roof"] = np.log1p(obs["obs_s_per_roof"].clip(lower=0))  # heavy tail
    obs = obs.rename(columns={"obs_s_per_roof": "obs_log_s_per_roof"})
    t = t.merge(obs.reset_index(), on=KEY, how="left", validate="one_to_one")
    g = pd.read_csv(GHSL_RAW)[[KEY, "s_1975", "s_1990", "s_2000", "s_2010"]]
    t = t.merge(g, on=KEY, how="left", validate="one_to_one")
    t["lp1991"] = np.log1p(t.pop_1991)
    t["lp2002"] = np.log1p(t.pop_2002)
    t["lp2011"] = np.log1p(t.pop_2011)
    t["lp2022"] = np.log1p(t.pop_2022)
    t["trend_0211"] = t.lp2011 - t.lp2002            # log change, no NaN
    rows = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    return t, rows


def metrics(y: np.ndarray, pred: np.ndarray, d: pd.DataFrame) -> dict:
    y = np.asarray(y, "float64")
    pred = np.clip(np.asarray(pred, "float64"), 0, None)
    pos = y > 0
    ratio = pred[pos] / y[pos]
    m = {"r2_log": r2_score(np.log1p(y), np.log1p(pred)),
         "medape": float(np.median(np.abs(pred[pos] - y[pos]) / y[pos])),
         "mae": float(np.mean(np.abs(pred - y))),
         "total_err": float(pred.sum() / y.sum() - 1),
         "n": int(len(y))}
    for c in ("change_2011_2022", "change_2002_2011"):
        w = (d[c].to_numpy()[pos] < WORST)
        m[f"ratio_{c}_lt40"] = float(np.median(ratio[w])) if w.any() else np.nan
        m[f"n_{c}_lt40"] = int(w.sum())
    return m


def fit_predict(d: pd.DataFrame, feats, learner, target, tr, te, seed) -> np.ndarray:
    # target "level": log1p(pop_2022); "change": log1p(pop_2022) - log1p(pop_2011)
    X = d[feats].to_numpy("float64")
    y = d.lp2022.to_numpy()
    off = d.lp2011.to_numpy() if target == "change" else np.zeros(len(d))
    mdl = make_learner(learner, seed).fit(X[tr], (y - off)[tr])
    return np.clip(np.expm1(mdl.predict(X[te]) + off[te]), 0, None)


def oof(d, feats, learner, target, folds, seed) -> np.ndarray:
    p = np.full(len(d), np.nan)
    for tr, va in folds:
        p[va] = fit_predict(d, feats, learner, target, tr, va, seed)
    return p


def size_rows(d: pd.DataFrame, pred: np.ndarray) -> list[dict]:
    y = d.pop_2022.to_numpy("float64")
    sc = pd.cut(d.pop_2011, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    out = []
    for lab in SIZE_LABELS:
        w = (sc == lab).to_numpy()
        ape = np.abs(pred[w] - y[w]) / y[w]
        out.append({"size_class": lab, "n": int(w.sum()), "medape": float(np.median(ape)),
                    "median_ratio": float(np.median(pred[w] / y[w])),
                    "total_err": float(pred[w].sum() / y[w].sum() - 1)})
    return out


# ---------------------------------------------------------------- R0 and GHS-POP

def gridded(t: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    out = []
    for name in ("ghs_2022_interp", "ghs_2025", "ghs_2020", "wp_2022"):
        for rs, m in (("all_4720", np.ones(len(t), bool)), ("subset_4599", rows)):
            d = t[m]
            out.append({"estimator": name, "rows": rs, **metrics(d.pop_2022, d[name], d)})
    return pd.DataFrame(out)


def ghs_drivers(t: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    # Which rows drive the GHS-POP R2log gap between 4720 and 4599 rows.
    y, p = np.log1p(t.pop_2022.to_numpy("float64")), np.log1p(t.ghs_2022_interp.to_numpy("float64"))
    se = (y - p) ** 2
    sst = ((y - y.mean()) ** 2).sum()
    boy = t.boycott_2011.astype(bool).to_numpy()
    groups = {"boycott_2011": boy,
              "pop_2022_eq_0": (t.pop_2022 == 0).to_numpy(),
              "pop_2011_eq_0_not_boycott": (~boy & (t.pop_2011 == 0)).to_numpy(),
              "excluded_any": ~rows}
    out = [{"group": "all_4720", "n": len(t), "sse_log": se.sum(), "sse_share": 1.0,
            "sst_log": sst, "r2_log": 1 - se.sum() / sst}]
    for g, m in groups.items():
        keep = ~m
        yk = y[keep]
        out.append({"group": g, "n": int(m.sum()), "sse_log": se[m].sum(),
                    "sse_share": se[m].sum() / se.sum(),
                    "mean_abs_logerr_in_group": float(np.mean(np.abs(y[m] - p[m]))) if m.any() else np.nan,
                    "sst_log": ((yk - yk.mean()) ** 2).sum(),
                    "r2_log_without_group": r2_score(yk, p[keep])})
    return pd.DataFrame(out)


def r0(t: pd.DataFrame, rows: np.ndarray):
    d = t[rows].reset_index(drop=True)
    specs = [(fs, lr, tg) for fs in FEATURE_SETS for lr in LEARNERS
             for tg in (("level",) if fs.startswith("v_") else ("level", "change"))]
    specs += [("iii_ii_fp_addr", "hgb_reference", tg) for tg in ("level", "change")]
    specs += [("iii_exact_change0211", "hgb_reference", tg) for tg in ("level", "change")]
    specs += [("iii_exact_change0211", "hgb_default", tg) for tg in ("level", "change")]
    fsets = dict(FEATURE_SETS, iii_exact_change0211=["lp2011", "change_2002_2011"] + FP + ADDR)
    res, sizes, preds = [], [], {}
    for prot, gcol in PROTOCOLS.items():
        for seed in SEEDS:
            folds = db.seeded_folds(d, gcol, seed)
            for fs, lr, tg in specs:
                p = oof(d, fsets[fs], lr, tg, folds, seed)
                preds.setdefault((fs, lr, tg, prot), []).append(p)
                res.append({"features": fs, "learner": lr, "target": tg, "protocol": prot,
                            "seed": seed, **metrics(d.pop_2022, p, d)})
                sizes += [{"features": fs, "learner": lr, "target": tg, "protocol": prot,
                           "seed": seed, **r} for r in size_rows(d, p)]
            log(f"R0 {prot} seed {seed} done")
    return pd.DataFrame(res), pd.DataFrame(sizes), preds


# ---------------------------------------------------------------- T1

def t1(d: pd.DataFrame):
    out, sizes, preds = [], [], {}
    nat = d.pop_2022.sum() / d.pop_2011.sum()
    mun = d.groupby("opstina_maticni_broj").pop_2022.transform("sum") / \
        d.groupby("opstina_maticni_broj").pop_2011.transform("sum")
    rate = (d.lp2011 - d.lp2002) / YEARS_02_11
    base = {"a_copy_2011": d.pop_2011.to_numpy("float64"),
            "b_national_factor": d.pop_2011.to_numpy("float64") * nat,
            "c_municipality_factor": (d.pop_2011 * mun).to_numpy("float64"),
            "d_own_trend": np.expm1(d.lp2011 + YEARS_11_22 * rate).to_numpy()}
    for k, p in base.items():
        preds[k] = p
        out.append({"estimator": k, "protocol": "none", "seed": -1, **metrics(d.pop_2022, p, d)})
        sizes += [{"estimator": k, "protocol": "none", "seed": -1, **r} for r in size_rows(d, p)]
    # e: lp2022 - lp2011 = k * 11 * rate, k by least squares on training folds only
    x, y = (YEARS_11_22 * rate).to_numpy(), (d.lp2022 - d.lp2011).to_numpy()
    for prot, gcol in PROTOCOLS.items():
        for seed in SEEDS:
            p, ks = np.full(len(d), np.nan), []
            for tr, va in db.seeded_folds(d, gcol, seed):
                k = float(x[tr] @ y[tr] / (x[tr] @ x[tr]))
                ks.append(k)
                p[va] = np.expm1(d.lp2011.to_numpy()[va] + k * x[va])
            preds.setdefault(("e_shrunk_trend", prot), []).append(p)
            out.append({"estimator": "e_shrunk_trend", "protocol": prot, "seed": seed,
                        "shrink_k_mean": np.mean(ks), "shrink_k_min": np.min(ks),
                        "shrink_k_max": np.max(ks), **metrics(d.pop_2022, p, d)})
            sizes += [{"estimator": "e_shrunk_trend", "protocol": prot, "seed": seed, **r}
                      for r in size_rows(d, p)]
    log(f"T1 national factor {nat:.5f} (sum pop_2022 / sum pop_2011 over {len(d)} rows)")
    return pd.DataFrame(out), pd.DataFrame(sizes), preds, nat


# ---------------------------------------------------------------- T2

def t2(d: pd.DataFrame) -> pd.DataFrame:
    specs = [(fs, lr, tg) for fs in FEATURE_SETS for lr in LEARNERS
             for tg in (("level",) if fs.startswith("v_") else ("level", "change"))]
    rate = (d.lp2011 - d.lp2002) / YEARS_02_11
    trend_pred = np.expm1(d.lp2011 + YEARS_11_22 * rate).to_numpy()
    out = []

    def run(design, frac_label, n_groups, draw, train_groups, gcol):
        tr = d[gcol].isin(train_groups).to_numpy()
        te = ~tr
        de = d[te]
        refs = {"ref_ghs_2022_interp": de.ghs_2022_interp.to_numpy("float64"),
                "ref_a_copy_2011": de.pop_2011.to_numpy("float64"),
                "ref_d_own_trend": trend_pred[te]}
        for k, p in refs.items():
            out.append({"design": design, "fraction": frac_label, "n_groups_enumerated": n_groups,
                        "draw": draw, "n_train": int(tr.sum()), "features": k, "learner": "none",
                        "target": "none", **metrics(de.pop_2022, p, de)})
        tri, tei = np.flatnonzero(tr), np.flatnonzero(te)
        for fs, lr, tg in specs:
            p = fit_predict(d, FEATURE_SETS[fs], lr, tg, tri, tei, draw)
            out.append({"design": design, "fraction": frac_label, "n_groups_enumerated": n_groups,
                        "draw": draw, "n_train": int(tr.sum()), "features": fs, "learner": lr,
                        "target": tg, **metrics(de.pop_2022, p, de)})

    muns = np.sort(d.opstina_maticni_broj.unique())
    for i, f in enumerate(T2_FRACTIONS):
        k = max(1, int(round(f * len(muns))))
        for draw in range(T2_DRAWS):
            rng = np.random.default_rng(10_000 + 100 * i + draw)
            run("municipality", f, k, draw, rng.choice(muns, k, replace=False), "opstina_maticni_broj")
        log(f"T2 municipalities fraction {f} ({k} of {len(muns)}) done")
    dist = np.sort(d.okrug_sifra.unique())
    for k in T2_DISTRICTS:
        if k == 1:
            draws = [np.array(c) for c in combinations(dist, 1)]
        else:
            rng = np.random.default_rng(20_000 + k)
            draws = [rng.choice(dist, k, replace=False) for _ in range(T2_DRAWS)]
        for draw, g in enumerate(draws):
            run("district", k / len(dist), k, draw, g, "okrug_sifra")
        log(f"T2 districts {k} of {len(dist)} ({len(draws)} draws) done")
    return pd.DataFrame(out)


def t2_summary(r: pd.DataFrame, ghs_medape: float, best_naive: float) -> pd.DataFrame:
    g = (r.groupby(["design", "n_groups_enumerated", "features", "learner", "target"])
         .agg(fraction=("fraction", "first"), n_draws=("draw", "size"),
              n_train_mean=("n_train", "mean"), n_eval_mean=("n", "mean"),
              medape_mean=("medape", "mean"), medape_std=("medape", "std"),
              r2_log_mean=("r2_log", "mean"), r2_log_std=("r2_log", "std"),
              total_err_mean=("total_err", "mean"),
              ratio_worst_2011_2022_mean=("ratio_change_2011_2022_lt40", "mean"))
         .reset_index())
    g["ghs_medape_full_rows"] = ghs_medape
    g["best_naive_medape_full_rows"] = best_naive
    return g


def t2_thresholds(s: pd.DataFrame) -> pd.DataFrame:
    # first municipality fraction where mean medAPE < 10%, < GHS-POP (same eval rows,
    # mean over draws) and < GHS-POP on the full 4599 rows
    m = s[s.design == "municipality"]
    ghs = m[m.features == "ref_ghs_2022_interp"].set_index("fraction").medape_mean
    out = []
    for (fs, lr, tg), g in m[m.learner != "none"].groupby(["features", "learner", "target"]):
        g = g.sort_values("fraction")
        def first(mask):
            f = g.fraction[np.asarray(mask)]
            return float(f.iloc[0]) if len(f) else np.nan
        out.append({"features": fs, "learner": lr, "target": tg,
                    "first_frac_medape_lt_10pct": first(g.medape_mean < 0.10),
                    "first_frac_below_ghs_same_rows": first(
                        g.medape_mean.to_numpy() < ghs.reindex(g.fraction).to_numpy()),
                    "first_frac_below_ghs_full_rows": first(g.medape_mean < g.ghs_medape_full_rows),
                    "first_frac_below_best_naive_full_rows": first(
                        g.medape_mean < g.best_naive_medape_full_rows)})
    return pd.DataFrame(out)


def plot_t2(s: pd.DataFrame, ghs: float, naive_name: str, naive: float, path) -> None:
    m = s[s.design == "municipality"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, lr in zip(axes, LEARNERS):
        for fs in FEATURE_SETS:
            tg = "level" if fs.startswith("v_") else "change"
            g = m[(m.features == fs) & (m.learner == lr) & (m.target == tg)].sort_values("fraction")
            ax.errorbar(g.fraction * 100, g.medape_mean * 100, yerr=g.medape_std * 100,
                        marker="o", capsize=3, label=f"{fs} (target {tg})")
        ax.axhline(ghs * 100, color="black", ls="--", lw=1, label="GHS-POP 2022 interp, 4599 rows")
        ax.axhline(naive * 100, color="gray", ls=":", lw=1.5,
                   label=f"best naive ({naive_name}), 4599 rows")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([2, 5, 10, 20, 40, 80])
        ax.set_xticklabels(["2", "5", "10", "20", "40", "80"])
        ax.set_yticks([6, 8, 10, 15, 20, 30, 50, 80])
        ax.set_yticklabels(["6", "8", "10", "15", "20", "30", "50", "80"])
        ax.minorticks_off()
        ax.set_xlabel("Municipalities enumerated in 2022 (%)")
        ax.set_title(f"{lr}, eval on non-enumerated municipalities (10 draws)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("medAPE (%), mean and std over draws (log scale)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- T3

def t3_slots(t: pd.DataFrame, period: str) -> pd.DataFrame:
    # Same feature slots for both periods. "fit": state 2002, history 1991, GHSL
    # 2000/1990/1975. "apply": state 2011, history 2002, GHSL 2010/2000/1990.
    if period == "fit":
        lp_now, lp_prev, gap = t.lp2002, t.lp1991, YEARS_91_02
        s_now, s_prev, s_prev2, g_old = t.s_2000, t.s_1990, t.s_1975, 15.0
    else:
        lp_now, lp_prev, gap = t.lp2011, t.lp2002, YEARS_02_11
        s_now, s_prev, s_prev2, g_old = t.s_2010, t.s_2000, t.s_1990, 10.0
    f = pd.DataFrame(index=t.index)
    f["lp_now"] = lp_now
    f["trend_prev_ann"] = (lp_now - lp_prev) / gap
    f["gs_log_now"] = np.log1p(s_now)
    f["gs_growth_recent_ann"] = np.log((s_now + EPS) / (s_prev + EPS)) / 10.0
    f["gs_growth_older_ann"] = np.log((s_prev + EPS) / (s_prev2 + EPS)) / g_old
    f["gs_log_per_cap"] = f.gs_log_now - lp_now
    for c in FP + ADDR:
        f[c] = t[c]
    return f


T3_SETS = {
    "census_only": ["lp_now", "trend_prev_ann"],
    "census_ghsl": ["lp_now", "trend_prev_ann", "gs_log_now", "gs_growth_recent_ann",
                    "gs_growth_older_ann", "gs_log_per_cap"],
    "ghsl_only_plus_size": ["lp_now", "gs_log_now", "gs_growth_recent_ann",
                            "gs_growth_older_ann", "gs_log_per_cap"],
    "ANACHRONISTIC_census_ghsl_fp_addr": ["lp_now", "trend_prev_ann", "gs_log_now",
                                          "gs_growth_recent_ann", "gs_growth_older_ann",
                                          "gs_log_per_cap"] + FP + ADDR,
}


def t3(t: pd.DataFrame, rows: np.ndarray):
    boy = t.boycott_2011.astype(bool)
    fit_rows = (~boy & t.pop_2011.notna() & (t.pop_1991 > 0) & (t.pop_2002 > 0)).to_numpy()
    counts = {"all": len(t), "boycott_2011 (pop_2011 NaN)": int(boy.sum()),
              "pop_1991 == 0": int((t.pop_1991 == 0).sum()),
              "pop_2002 == 0": int((t.pop_2002 == 0).sum()),
              "pop_1991 NaN": int(t.pop_1991.isna().sum()),
              "pop_2002 NaN": int(t.pop_2002.isna().sum()),
              "ghsl s_1975..s_2010 NaN": int(t[["s_1975", "s_1990", "s_2000", "s_2010"]].isna().any(axis=1).sum()),
              "fit rows": int(fit_rows.sum()), "apply/eval rows": int(rows.sum()),
              "eval rows with pop_2002 == 0": int((rows & (t.pop_2002 == 0)).sum())}
    ffit, fapp = t3_slots(t, "fit")[fit_rows], t3_slots(t, "apply")[rows]
    y = ((t.lp2011 - t.lp2002) / YEARS_02_11)[fit_rows].to_numpy()
    d = t[rows].reset_index(drop=True)
    out, sizes, preds, insample = [], [], {}, []
    for fs, cols in T3_SETS.items():
        for lr in LEARNERS:
            mdl = make_learner(lr, 0).fit(ffit[cols].to_numpy("float64"), y)
            ins = mdl.predict(ffit[cols].to_numpy("float64"))
            ann = mdl.predict(fapp[cols].to_numpy("float64"))
            p = np.clip(np.expm1(d.lp2011.to_numpy() + YEARS_11_22 * ann), 0, None)
            name = f"T3_{lr}__{fs}"
            preds[name] = p
            insample.append({"estimator": name, "fit_r2_annual_change_insample": r2_score(y, ins),
                             "fit_mean_annual_change": float(y.mean()),
                             "pred_mean_annual_change_2011_2022": float(ann.mean()),
                             "true_mean_annual_change_2011_2022": float(
                                 ((d.lp2022 - d.lp2011) / YEARS_11_22).mean())})
            out.append({"estimator": name, "protocol": "none", "seed": -1,
                        **metrics(d.pop_2022, p, d)})
            sizes += [{"estimator": name, "protocol": "none", "seed": -1, **r}
                      for r in size_rows(d, p)]
    return pd.DataFrame(out), pd.DataFrame(sizes), preds, counts, pd.DataFrame(insample)


# ---------------------------------------------------------------- main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t, rows = load()
    obs_cols = [c for c in t.columns if c.startswith("obs_")]
    FEATURE_SETS["iv_iii_ghsl2018"] = FEATURE_SETS["iii_ii_fp_addr"] + obs_cols
    FEATURE_SETS["v_fp_addr_ghsl_nocensus"] = FP + ADDR + obs_cols
    d = t[rows].reset_index(drop=True)
    log(f"rows all {len(t)} | eval subset {len(d)} | municipalities {d.opstina_maticni_broj.nunique()}"
        f" | districts {d.okrug_sifra.nunique()} | obs GHSL cols {len(obs_cols)} | NaN obs rows "
        f"{int(d[obs_cols].isna().any(axis=1).sum())} | NaN addresses {int(d.log_n_adresa.isna().sum())}")

    # cross-check own metrics against core.cv.oof_metrics on GHS-POP
    chk = db.oof_metrics(d.pop_2022.to_numpy("float64"), d.ghs_2022_interp.to_numpy("float64"), d)
    mine = metrics(d.pop_2022, d.ghs_2022_interp, d)
    log(f"check GHS 4599: oof_metrics r2 {chk['oof_r2_log']:.4f} medape {chk['oof_medape']:.4f}"
        f" | mine r2 {mine['r2_log']:.4f} medape {mine['medape']:.4f}")

    gr = gridded(t, rows)
    gr.to_csv(OUT / "r0_gridded_both_rowsets.csv", index=False, float_format="%.5f")
    drv = ghs_drivers(t, rows)
    drv.to_csv(OUT / "r0_ghs_rowset_drivers.csv", index=False, float_format="%.5f")
    log(gr.to_string(float_format=lambda v: f"{v:.4f}"))
    log(drv.to_string(float_format=lambda v: f"{v:.4f}"))

    t1r, t1s, t1p, nat = t1(d)
    t1r.to_csv(OUT / "t1_naive_per_seed.csv", index=False, float_format="%.5f")
    log(t1r.groupby(["estimator", "protocol"], sort=False).mean(numeric_only=True)
        .to_string(float_format=lambda v: f"{v:.4f}"))

    t3r, t3s, t3p, counts, t3ins = t3(t, rows)
    t3r.to_csv(OUT / "t3_temporal_transfer.csv", index=False, float_format="%.5f")
    t3ins.to_csv(OUT / "t3_fit_diagnostics.csv", index=False, float_format="%.6f")
    pd.Series(counts).to_csv(OUT / "t3_row_counts.csv", header=["n"])
    log("T3 counts", counts)
    log(t3r.to_string(float_format=lambda v: f"{v:.4f}"))
    log(t3ins.to_string(float_format=lambda v: f"{v:.5f}"))
    log(f"elapsed {time.time() - t0:.0f} s")

    r0r, r0s, r0p = r0(t, rows)
    r0r.to_csv(OUT / "r0_label_models_per_seed.csv", index=False, float_format="%.5f")
    r0m = (r0r.groupby(["features", "learner", "target", "protocol"], sort=False)
           .agg(["mean", "std"]).drop(columns=["seed", "n"], level=0))
    r0m.columns = [f"{a}_{b}" for a, b in r0m.columns]
    r0m = r0m.reset_index()
    r0m.to_csv(OUT / "r0_label_models.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    log(r0m[["features", "learner", "target", "protocol", "r2_log_mean", "medape_mean",
             "mae_mean", "total_err_mean", "ratio_change_2011_2022_lt40_mean",
             "ratio_change_2002_2011_lt40_mean"]].to_string(float_format=lambda v: f"{v:.4f}"))
    log(f"elapsed {time.time() - t0:.0f} s")

    # T4: best label-using (lowest medAPE, municipality protocol) and best no-label
    mm = r0m[r0m.protocol == "opstina"].sort_values("medape_mean").iloc[0]
    best_lab = (mm.features, mm.learner, mm.target)
    nolab = pd.concat([t1r[t1r.estimator.isin(["a_copy_2011", "d_own_trend"])], t3r])
    best_nolab = nolab.sort_values("medape").iloc[0].estimator
    s4 = [r0s[(r0s.features == best_lab[0]) & (r0s.learner == best_lab[1]) & (r0s.target == best_lab[2])]
          .groupby(["protocol", "size_class"], sort=False).mean(numeric_only=True).reset_index()
          .assign(estimator="LABEL_" + "__".join(best_lab))]
    for name, src in ((best_nolab, t3s if best_nolab.startswith("T3") else t1s),
                      ("a_copy_2011", t1s), ("b_national_factor", t1s),
                      ("c_municipality_factor", t1s), ("d_own_trend", t1s)):
        s4.append(src[src.estimator == name].groupby(["protocol", "size_class"], sort=False)
                  .mean(numeric_only=True).reset_index().assign(estimator=name))
    for g in ("ghs_2022_interp", "ghs_2025"):
        s4.append(pd.DataFrame(size_rows(d, d[g].to_numpy("float64"))).assign(estimator=g, protocol="none"))
    t4 = pd.concat(s4)[["estimator", "protocol", "size_class", "n", "medape", "median_ratio",
                        "total_err"]]
    t4.to_csv(OUT / "t4_error_by_size.csv", index=False, float_format="%.5f")
    log("T4 best label-using:", best_lab, "| best no-label:", best_nolab)
    log(t4.pivot_table(index=["estimator", "protocol"], columns="size_class", values="medape",
                       sort=False)[SIZE_LABELS].to_string(float_format=lambda v: f"{v:.4f}"))

    # T2
    ghs_med = metrics(d.pop_2022, d.ghs_2022_interp, d)["medape"]
    naive = t1r[t1r.estimator.isin(["a_copy_2011", "d_own_trend"])].set_index("estimator").medape
    naive_name, naive_med = naive.idxmin(), naive.min()
    t2r = t2(d)
    t2r.to_csv(OUT / "t2_partial_census_per_draw.csv", index=False, float_format="%.5f")
    t2s = t2_summary(t2r, ghs_med, naive_med)
    t2s.to_csv(OUT / "t2_partial_census.csv", index=False, float_format="%.5f")
    thr = t2_thresholds(t2s)
    thr.to_csv(OUT / "t2_thresholds.csv", index=False)
    plot_t2(t2s, ghs_med, naive_name, naive_med, OUT / "t2_learning_curve.png")
    log(t2s.to_string(float_format=lambda v: f"{v:.4f}"))
    log(thr.to_string())

    # summary: one row per estimator on the 4599 rows
    summ = []
    for _, r in r0m.iterrows():
        summ.append({"test": "R0", "estimator": f"{r.features}__{r.learner}__{r.target}",
                     "protocol": r.protocol, "uses_2022": "settlement labels (OOF)",
                     **{k: r[f"{k}_mean"] for k in ("r2_log", "medape", "mae", "total_err",
                                                    "ratio_change_2011_2022_lt40",
                                                    "ratio_change_2002_2011_lt40")}})
    use = {"a_copy_2011": "none", "b_national_factor": "national 2022 total",
           "c_municipality_factor": "municipality 2022 totals",
           "d_own_trend": "none", "e_shrunk_trend": "settlement labels (1 parameter, OOF)"}
    t1m = t1r.groupby(["estimator", "protocol"], sort=False).mean(numeric_only=True).reset_index()
    for src, test in ((t1m, "T1"), (t3r, "T3")):
        for _, r in src.iterrows():
            summ.append({"test": test, "estimator": r.estimator, "protocol": r.protocol,
                         "uses_2022": use.get(r.estimator, "none"),
                         **{k: r[k] for k in ("r2_log", "medape", "mae", "total_err",
                                              "ratio_change_2011_2022_lt40",
                                              "ratio_change_2002_2011_lt40")}})
    for _, r in gr[gr.rows == "subset_4599"].iterrows():
        summ.append({"test": "gridded", "estimator": r.estimator, "protocol": "none",
                     "uses_2022": "WorldPop: census-fitted" if r.estimator == "wp_2022" else "none",
                     **{k: r[k] for k in ("r2_log", "medape", "mae", "total_err",
                                          "ratio_change_2011_2022_lt40",
                                          "ratio_change_2002_2011_lt40")}})
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False, float_format="%.5f")
    log(f"total elapsed {time.time() - t0:.0f} s")



if __name__ == "__main__":
    main()
