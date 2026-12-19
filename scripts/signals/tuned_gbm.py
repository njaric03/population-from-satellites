import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals.common import KEY

# Do tuned CatBoost, XGBoost and LightGBM close the gap to TabPFN under the reference
# protocol of analysis.depopulation_bias (same table, filters, seeded outer GroupKFold by
# municipality and by district, 5 seeds, metrics and ratio bins)?
# Nested validation: for seed 0, each outer fold is tuned on its training rows only, with
# an inner GroupKFold (3 folds, same grouping column) and Optuna TPE. Seeds 1 to 4 reuse,
# per protocol, the median of the 5 per-fold choices of seed 0 and only fit and predict.
# Untuned library defaults and the HGB reference run on the same folds.
#
# Usage (from repo root, PYTHONPATH=.):
#   python -m scripts.signals.tuned_gbm run --learner lightgbm --trials 20 --threads 1
#   python -m scripts.signals.tuned_gbm run --learner hgb
#   python -m scripts.signals.tuned_gbm aggregate

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

OUT = config.SIGNALS4_OUT
PARTIAL = OUT / "partial"
OBS_FILE = "ghsl_observed_2018_features.csv"
OBS_DIRS = [config.SIGNALS2_OUT]

LEARNERS = ["lightgbm", "xgboost", "catboost"]
INNER_FOLDS = 3
MAX_TREES = 3000
EARLY_STOP = 100
CITY_POP = 50_000
TUNE_SEED = 0


def load_table() -> tuple[pd.DataFrame, np.ndarray, dict]:
    # Reference key table and filters, plus the 15 observed GHSL 2018 features.
    t = db.build_key_table()
    t = t.dropna(subset=db.ATRIBUTI).reset_index(drop=True)
    obs, obs_path = observed_features()
    obs_cols = [c for c in obs.columns if c != KEY]
    t = t.merge(obs, on=KEY, how="left", validate="one_to_one")
    dep = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    feats = {"footprints": db.ATRIBUTI,
             "footprints_addresses": db.ATRIBUTI + db.ADRESE,
             "footprints_ghsl_observed_2018": db.ATRIBUTI + obs_cols}
    print(f"settlements {len(t)} | dep subset {int(dep.sum())} | obs file {obs_path} | "
          f"obs non-missing {int(t[obs_cols].notna().all(axis=1).sum())}", flush=True)
    return t, dep, feats


def observed_features() -> tuple[pd.DataFrame, str]:
    # The features CSV is written with 6 significant digits; r3 trained on full precision
    # (the worst-bin ratio differs in the third decimal), so rebuild from the raw zonal
    # stats when present and fall back to the CSV otherwise.
    from scripts.signals import ghsl_observed as go
    if go.RAW_CSV.exists():
        raw = pd.read_csv(go.RAW_CSV).set_index(KEY)
        for k in ("n_nres", "bufrac_n_valid"):
            if k not in raw:
                raw[k] = np.nan
        f = go.build_features(raw).dropna(axis=1, how="all").reset_index()
        return f, f"{go.RAW_CSV} (full precision via ghsl_observed.build_features)"
    p = next(d / OBS_FILE for d in OBS_DIRS if (d / OBS_FILE).exists())
    return pd.read_csv(p), str(p)


# ---------- learners ----------

def suggest(learner: str, trial) -> dict:
    # Search spaces; n_estimators is set by early stopping, not sampled.
    lr = trial.suggest_float("learning_rate", 0.02, 0.3, log=True)
    if learner == "lightgbm":
        return {"learning_rate": lr,
                "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True)}
    if learner == "xgboost":
        return {"learning_rate": lr,
                "max_depth": trial.suggest_int("max_depth", 2, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True)}
    # catboost, symmetric trees: no min leaf size parameter; depth capped at 8 for cost
    return {"learning_rate": lr,
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "rsm": trial.suggest_float("rsm", 0.4, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True)}


INT_PARAMS = {"num_leaves", "max_depth", "min_child_samples", "depth", "n_estimators"}


def build(learner: str, params: dict | None, seed: int, threads: int, n_trees: int | None,
          early: bool):
    # params None means library defaults (only seed and thread count set).
    if learner == "lightgbm":
        import lightgbm as lgb
        kw = {"random_state": seed, "n_jobs": threads, "verbose": -1}
        if params is not None:
            kw.update(params, subsample_freq=1, n_estimators=n_trees or MAX_TREES)
        return lgb.LGBMRegressor(**kw)
    if learner == "xgboost":
        import xgboost as xgb
        kw = {"random_state": seed, "n_jobs": threads, "tree_method": "hist"}
        if params is not None:
            kw.update(params, n_estimators=n_trees or MAX_TREES)
            if early:
                kw["early_stopping_rounds"] = EARLY_STOP
        return xgb.XGBRegressor(**kw)
    import catboost as cb
    kw = {"random_seed": seed, "thread_count": threads, "verbose": 0,
          "allow_writing_files": False}
    if params is not None:
        kw.update(params, bootstrap_type="Bernoulli", iterations=n_trees or MAX_TREES)
        if early:
            kw["early_stopping_rounds"] = EARLY_STOP
    return cb.CatBoostRegressor(**kw)


def fit_early(learner, params, Xtr, ytr, Xva, yva, seed, threads) -> tuple[float, int]:
    # Fit with early stopping on the inner validation part; returns (rmse, n_trees).
    m = build(learner, params, seed, threads, None, early=True)
    if learner == "lightgbm":
        import lightgbm as lgb
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        n = int(m.best_iteration_)
        p = m.predict(Xva, num_iteration=n)
    elif learner == "xgboost":
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        n = int(m.best_iteration) + 1
        p = m.predict(Xva, iteration_range=(0, n))
    else:
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        n = int(m.get_best_iteration()) + 1
        p = m.predict(Xva, ntree_end=n)
    return float(np.sqrt(np.mean((p - yva) ** 2))), max(n, 1)


def tune(learner, X, y, groups, rows, seed, trials, threads, tag) -> dict:
    # Optuna TPE on outer-training rows only; inner GroupKFold on the same grouping column.
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    gkf = GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    inner = [(rows[a], rows[b]) for a, b in gkf.split(rows, groups=groups[rows])]
    for a, b in inner:
        if set(groups[a]) & set(groups[b]):
            raise ValueError("inner fold group leak")
        if not set(a) | set(b) <= set(rows):
            raise ValueError("inner fold uses rows outside outer training")

    def objective(trial):
        params = suggest(learner, trial)
        res = [fit_early(learner, params, X[a], y[a], X[b], y[b], seed, threads)
               for a, b in inner]
        trial.set_user_attr("n_trees", [n for _, n in res])
        return float(np.mean([r for r, _ in res]))

    sampler = optuna.samplers.TPESampler(seed=hash_seed(tag))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    best = study.best_trial
    params = dict(best.params)
    params["n_estimators"] = int(round(np.mean(best.user_attrs["n_trees"])))
    hist = [{"tag": tag, "trial": tr.number, "inner_rmse": tr.value, **tr.params,
             "n_trees_inner": tr.user_attrs.get("n_trees")} for tr in study.trials]
    return {"params": params, "inner_rmse": float(best.value), "history": hist}


def hash_seed(tag: str) -> int:
    # stable across runs (python hash() is salted)
    return int.from_bytes(tag.encode(), "little") % (2**31 - 1)


def median_params(chosen: list[dict]) -> dict:
    out = {}
    for k in chosen[0]:
        v = float(np.median([c[k] for c in chosen]))
        out[k] = int(round(v)) if k in INT_PARAMS else v
    return out


def fit_predict(learner, params, Xtr, ytr, Xte, seed, threads) -> np.ndarray:
    if params is None:
        m = build(learner, None, seed, threads, None, early=False)
    else:
        p = {k: v for k, v in params.items() if k != "n_estimators"}
        m = build(learner, p, seed, threads, params["n_estimators"], early=False)
    return m.fit(Xtr, ytr).predict(Xte)


# ---------- runs ----------

def run_one(t, dep, learner, mode, fs, cols, trials, threads) -> None:
    name = f"{learner}_{mode}__{fs}"
    done = PARTIAL / f"{name}__rows.csv"
    if done.exists():
        print("skip (exists)", name, flush=True)
        return
    t0 = time.time()
    X, y = t[cols].to_numpy("float64"), t["ylog"].to_numpy()
    rows, oof, hp, hist = [], [], {}, []
    for protocol, group_col in db.PROTOKOLI.items():
        groups = t[group_col].to_numpy()
        chosen = []
        for seed in db.SEMENA:
            folds = db.seeded_folds(t, group_col, seed)
            pred = np.full(len(t), np.nan)
            for k, (tr, va) in enumerate(folds):
                if learner == "hgb":
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    m = HistGradientBoostingRegressor(**db.CFG_GBM, random_state=seed)
                    pred[va] = m.fit(X[tr], y[tr]).predict(X[va])
                    continue
                params = None
                if mode == "tuned":
                    if seed == TUNE_SEED:
                        tag = f"{name}|{protocol}|fold{k}"
                        ckpt = PARTIAL / f"{name}__tune_{protocol}_fold{k}.json"
                        if ckpt.exists():   # survives a restart; same tag, same result
                            r = json.loads(ckpt.read_text())
                        else:
                            r = tune(learner, X, y, groups, tr, seed, trials, threads, tag)
                            ckpt.write_text(json.dumps(r))
                        chosen.append(r["params"])
                        hp.setdefault(protocol, {})[f"seed0_fold{k}"] = {
                            "params": r["params"], "inner_rmse": r["inner_rmse"]}
                        hist += [{"protocol": protocol, **h} for h in r["history"]]
                        params = r["params"]
                        print(f"  {name} {protocol} fold {k}: inner rmse {r['inner_rmse']:.4f}"
                              f" {r['params']} ({time.time() - t0:.0f} s)", flush=True)
                    else:
                        params = hp[protocol]["median_seeds_1_4"]
                pred[va] = fit_predict(learner, params, X[tr], y[tr], X[va], seed, threads)
            if mode == "tuned" and seed == TUNE_SEED:
                hp[protocol]["median_seeds_1_4"] = median_params(chosen)
            pred = np.clip(np.expm1(pred), 0, None)
            if np.isnan(pred).any():
                raise ValueError("missing OOF prediction")
            oof.append(pd.DataFrame({KEY: t[KEY], "learner": learner, "mode": mode,
                                     "feature_set": fs, "protocol": protocol, "seed": seed,
                                     "prediction": pred}))
            rows += [{"estimator": name, "deployable": True, "protocol": protocol,
                      "seed": seed, **r} for r in db.evaluate(t, dep, pred)]
            rows += city_rows(t, pred, name, protocol, seed)
        print(f"{name} {protocol} done ({time.time() - t0:.0f} s)", flush=True)
    pd.concat(oof).to_parquet(PARTIAL / f"{name}__oof.parquet", index=False)
    if hp:
        (PARTIAL / f"{name}__params.json").write_text(json.dumps(hp, indent=1))
        pd.DataFrame(hist).to_csv(PARTIAL / f"{name}__trials.csv", index=False)
    pd.DataFrame(rows).to_csv(done, index=False)   # written last: marks completion
    (PARTIAL / f"{name}__time.json").write_text(json.dumps(
        {"wall_s": time.time() - t0, "trials": trials if mode == "tuned" else 0,
         "threads": threads}))
    print(f"WROTE {name} ({time.time() - t0:.0f} s)", flush=True)


def city_rows(t, pred, name, protocol, seed) -> list[dict]:
    big = (t["pop"] > CITY_POP).to_numpy()
    r = pred[big] / t["pop"].to_numpy("float64")[big]
    return [{"estimator": name, "deployable": True, "protocol": protocol, "seed": seed,
             "analysis": "cities", "subset": f"pop_gt_{CITY_POP}", "bin": "", "stat": s,
             "value": v, "n": int(big.sum())}
            for s, v in (("median_ratio", float(np.median(r))),
                         ("share_under_0.8", float(np.mean(r < 0.8))))]


def cmd_run(a) -> None:
    PARTIAL.mkdir(parents=True, exist_ok=True)
    t, dep, feats = load_table()
    modes = ["default"] if a.learner == "hgb" else a.modes.split(",")
    for fs in a.features.split(",") if a.features else feats:
        for mode in modes:
            run_one(t, dep, a.learner, "reference" if a.learner == "hgb" else mode, fs,
                    feats[fs], a.trials, a.threads)


# ---------- aggregate ----------

SUMMARY = {
    "r2_log": ("metrics", "all", "", "oof_r2_log"),
    "medape": ("metrics", "all", "", "oof_medape"),
    "worst_bin_ratio_2002_2011": ("ratio_by_change_2002_2011", "all", "< -40%", "median_ratio"),
    "worst_bin_share_over_1.5_2002_2011": ("ratio_by_change_2002_2011", "all", "< -40%",
                                           "share_over_1.5"),
    "worst_bin_ratio_2011_2022": ("ratio_by_change_2011_2022", "all", "< -40%", "median_ratio"),
    "worst_bin_share_over_1.5_2011_2022": ("ratio_by_change_2011_2022", "all", "< -40%",
                                           "share_over_1.5"),
    "cities_median_ratio": ("cities", f"pop_gt_{CITY_POP}", "", "median_ratio"),
}


def cmd_aggregate(_a) -> None:
    files = sorted(PARTIAL.glob("*__rows.csv"))
    per_seed = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files])
    per_seed["bin"] = per_seed["bin"].fillna("")
    per_seed.to_csv(OUT / "tuned_gbm_rows_per_seed.csv", index=False, float_format="%.5f")
    tidy = db.summarize(per_seed.drop(columns="seed").to_dict("records"))
    tidy.to_csv(OUT / "tuned_gbm_tidy.csv", index=False, float_format="%.4f")

    out = []
    for key, (an, sub, b, st) in SUMMARY.items():
        s = tidy[(tidy.analysis == an) & (tidy.subset == sub) & (tidy.bin == b)
                 & (tidy.stat == st)]
        out.append(s.assign(metric=key)[["estimator", "protocol", "metric", "mean", "std",
                                         "n_seeds", "n"]])
    summ = pd.concat(out)
    summ[["learner_mode", "feature_set"]] = summ.estimator.str.split("__", expand=True)
    summ = summ[["learner_mode", "feature_set", "protocol", "metric", "mean", "std",
                 "n_seeds", "n"]]
    summ.to_csv(OUT / "tuned_gbm_summary.csv", index=False, float_format="%.4f")

    hp = {f.name.removesuffix("__params.json"): json.loads(f.read_text())
          for f in sorted(PARTIAL.glob("*__params.json"))}
    (OUT / "tuned_gbm_hyperparams.json").write_text(json.dumps(hp, indent=1))
    trials = [pd.read_csv(f).assign(estimator=f.name.removesuffix("__trials.csv"))
              for f in sorted(PARTIAL.glob("*__trials.csv"))]
    if trials:
        pd.concat(trials).to_csv(OUT / "tuned_gbm_trials.csv", index=False)
    oof = pd.concat([pd.read_parquet(f) for f in sorted(PARTIAL.glob("*__oof.parquet"))])
    oof.to_parquet(OUT / "tuned_gbm_oof.parquet", index=False)
    times = {f.name.removesuffix("__time.json"): json.loads(f.read_text())
             for f in sorted(PARTIAL.glob("*__time.json"))}
    (OUT / "tuned_gbm_wall_times.json").write_text(json.dumps(times, indent=1))

    pd.set_option("display.width", 250)
    piv = summ.pivot_table(index=["learner_mode", "feature_set"], columns=["metric", "protocol"],
                           values="mean", sort=False)
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    sd = summ[summ.metric == "r2_log"].pivot_table(index=["learner_mode", "feature_set"],
                                                   columns="protocol", values="std", sort=False)
    print("\nR2log std over seeds:\n" + sd.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\noof rows {len(oof)} | estimators {per_seed.estimator.nunique()}")


def cmd_versions(_a) -> None:
    import catboost, lightgbm, optuna, sklearn, xgboost
    print({"python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "sklearn": sklearn.__version__,
           "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__,
           "catboost": catboost.__version__, "optuna": optuna.__version__})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--learner", required=True, choices=LEARNERS + ["hgb"])
    r.add_argument("--modes", default="default,tuned")
    r.add_argument("--features", default="")
    r.add_argument("--trials", type=int, default=20)
    r.add_argument("--threads", type=int, default=1)
    sub.add_parser("aggregate")
    sub.add_parser("versions")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate, "versions": cmd_versions}[a.cmd](a)


if __name__ == "__main__":
    main()
