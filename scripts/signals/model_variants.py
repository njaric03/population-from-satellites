import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals import evaluate as ev
from scripts.signals.size_confound import load, run_oof

# R2: is the over-estimate in depopulating settlements specific to the reference GBM?
# Same table, filters, seeded GroupKFold and metrics; only the learner changes.

OUT = config.SIGNALS2_OUT
# ridge: these GHSL columns are unbounded ratios and get log1p; footprint columns in
# FP_LOG are already log1p in the key table, the rest are shares or heights
RIDGE_LOG = ["ghs_s_per_roof", "ghs_v_per_roof"]

HGB = {
    "hgb_reference": db.CFG_GBM,
    "hgb_shallow": {"max_iter": 400, "learning_rate": 0.05, "max_depth": 3,
                    "l2_regularization": 1.0},
    "hgb_deep": {"max_iter": 400, "learning_rate": 0.05, "max_depth": None,
                 "max_leaf_nodes": 63, "min_samples_leaf": 5, "l2_regularization": 0.0},
    "hgb_regularized": {"max_iter": 600, "learning_rate": 0.03, "max_depth": 6,
                        "min_samples_leaf": 50, "l2_regularization": 10.0},
}
LEARNERS = ["ridge", "random_forest", *HGB]


def make(learner: str, seed: int):
    if learner == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if learner == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                     n_jobs=4, random_state=seed)
    return HistGradientBoostingRegressor(**HGB[learner], random_state=seed)


def predict(name: str, t: pd.DataFrame, inputs: list[str], folds, seed: int) -> np.ndarray:
    learner = name.split("__")[0]
    X = t[inputs].copy()
    if learner == "ridge":
        for c in RIDGE_LOG:
            if c in X:
                X[c] = np.log1p(X[c].clip(lower=0))
    X, y = X.to_numpy("float64"), t["ylog"].to_numpy()
    pred = np.full(len(t), np.nan)
    for tr, va in folds:
        pred[va] = np.expm1(make(learner, seed).fit(X[tr], y[tr]).predict(X[va]))
    return np.clip(pred, 0, None)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t, dep = load()
    feats = {"footprints": db.ATRIBUTI, "footprints_ghsl_static": db.ATRIBUTI + ev.GHSL_STATIC}
    specs = [(f"{lr}__{fn}", cols) for lr in LEARNERS for fn, cols in feats.items()]
    _, rows = run_oof(t, dep, specs, make=predict)
    per_seed = pd.DataFrame(rows)
    tidy = db.summarize(per_seed.drop(columns="seed").to_dict("records"))
    tidy.to_csv(OUT / "r2_model_variants_tidy.csv", index=False, float_format="%.4f")

    # compact summary: R2log, medAPE and worst-bin median ratio (mean, std over seeds)
    sel = {"r2_log": ("metrics", "all", "", "oof_r2_log"),
           "medape": ("metrics", "all", "", "oof_medape"),
           "worst_bin_ratio": ("ratio_by_change_2002_2011", "all", "< -40%", "median_ratio"),
           "worst_bin_share_over_1.5": ("ratio_by_change_2002_2011", "all", "< -40%",
                                        "share_over_1.5"),
           "best_bin_ratio": ("ratio_by_change_2002_2011", "all", ">= 0%", "median_ratio")}
    out = []
    for key, (an, sub, b, st) in sel.items():
        s = tidy[(tidy.analysis == an) & (tidy.subset == sub) & (tidy.bin.fillna("") == b)
                 & (tidy.stat == st)]
        out.append(s.assign(metric=key)[["estimator", "protocol", "metric", "mean", "std", "n"]])
    summ = pd.concat(out)
    summ[["learner", "features"]] = summ.estimator.str.split("__", expand=True)
    summ = summ.drop(columns="estimator")[["learner", "features", "protocol", "metric", "mean",
                                           "std", "n"]]
    summ.to_csv(OUT / "r2_model_variants.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(summ.pivot_table(index=["learner", "features"], columns=["metric", "protocol"],
                           values="mean", sort=False).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
