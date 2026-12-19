"""Two scenarios on the same folds: 'nocensus' (buildings + addresses) and 'refresh'
(adds census 2011 and the 2002-2011 trend, and predicts the log change from 2011).

    python refresh.py run --model xgb            # fixed parameters
    python refresh.py run --model xgb_tuned      # random search inside each training fold
    python refresh.py summarize
Census 2022 is used only as the training target of the other folds.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import tabfm_bench as b

REF = b.REF
OUT = b.OUT / "refresh"
FPA = b.FEATURES["footprints_addresses"]
COLS = {"nocensus": FPA, "refresh": FPA + ["log_pop_2011", "change_2002_2011"]}
N_CONFIGS, INNER = 12, 3


def data():
    t, dep = b.load_table()
    t["log_pop_2011"] = np.log1p(t.pop_2011.astype("float64"))
    return t, dep


def booster(kind, seed, p=None):
    # Defaults mirror the reference GBM: 400 rounds, rate 0.05, depth 6, l2 1.
    p = {"n": 400, "lr": 0.05, "depth": 6, "l2": 1.0, "sub": 1.0, "leaf": 20, **(p or {})}
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=p["n"], learning_rate=p["lr"], max_depth=p["depth"],
                            reg_lambda=p["l2"], subsample=p["sub"], colsample_bytree=p["sub"],
                            min_child_weight=p["leaf"], tree_method="hist", n_jobs=2, random_state=seed)
    if kind == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=p["n"], learning_rate=p["lr"], depth=p["depth"],
                                 l2_leaf_reg=p["l2"], rsm=p["sub"], min_data_in_leaf=p["leaf"],
                                 thread_count=2, random_seed=seed, verbose=0, allow_writing_files=False)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=p["n"], learning_rate=p["lr"], max_depth=p["depth"],
                                         l2_regularization=p["l2"], max_features=p["sub"],
                                         min_samples_leaf=p["leaf"], random_state=seed)


def predict(model, seed, X, y, groups, tr, va):
    if model == "ridge":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))
        return m.fit(X[tr], y[tr]).predict(X[va])
    kind, _, tuned = model.partition("_")
    if kind in ("gbm", "xgb", "cat"):
        best = None
        if tuned:
            from sklearn.model_selection import GroupKFold
            rng, scores = np.random.default_rng(1000 + seed), []
            grid = [{}] + [{"n": int(rng.choice([200, 400, 800])), "lr": float(rng.choice([.02, .03, .05, .1])),
                            "depth": int(rng.integers(3, 9)), "l2": float(10 ** rng.uniform(-1, 1.5)),
                            "sub": float(rng.uniform(.4, 1)), "leaf": int(rng.choice([1, 5, 10, 20, 40]))}
                           for _ in range(N_CONFIGS - 1)]
            folds = list(GroupKFold(INNER).split(tr, groups=groups[tr]))
            for p in grid:
                e = [np.mean((booster(kind, seed, p).fit(X[tr[i]], y[tr[i]]).predict(X[tr[j]]) - y[tr[j]]) ** 2)
                     for i, j in folds]
                scores.append(np.mean(e))
            best = grid[int(np.argmin(scores))]
        return booster(kind, seed, best).fit(X[tr], y[tr]).predict(X[va])
    import tabfm_more as m
    if model in ("kumo", "causilo"):
        return np.ravel(getattr(m, model)(seed, X[tr], y[tr], X[va])[0])
    return np.ravel(b.MODELS[model][0](seed, "cuda").fit(X[tr], y[tr]).predict(X[va]))


def score(t, ok, p):
    pop = t["pop"].to_numpy("float64")
    worst, big = ok & (t.change_2011_2022 < -0.4).to_numpy(), ok & (pop >= 50_000)
    y, q, e = np.log1p(pop[ok]), np.log1p(p[ok]), np.abs(p - pop)[ok]
    return {"r2_log": 1 - ((q - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "medape": np.median(e / pop[ok]), "wmape": e.sum() / pop[ok].sum(), "bias": p[ok].sum() / pop[ok].sum(),
            "loss_over_40": np.median(p[worst] / pop[worst]), "over_50k": np.median(p[big] / pop[big])}


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t, ok = data()
    y = t.ylog.to_numpy()
    for sc in a.scenarios:
        X = t[COLS[sc]].to_numpy("float64")
        off = t.log_pop_2011.to_numpy() if sc == "refresh" else np.zeros(len(t))
        for prot in a.protocols:
            g = t[REF["PROTOKOLI"][prot]].to_numpy() if isinstance(REF["PROTOKOLI"][prot], str) else None
            for seed in a.seeds:
                f = OUT / f"{a.model}__{sc}__{prot}__{seed}.npy"
                if f.exists():
                    continue
                p, t0 = np.zeros(len(t)), time.time()
                for tr, va in REF["seeded_folds"](t, REF["PROTOKOLI"][prot], seed):
                    tr = tr[ok[tr]] if sc == "refresh" else tr
                    va = va[ok[va]] if sc == "refresh" else va
                    p[va] = np.expm1(predict(a.model, seed, X, y - off, g, tr, va) + off[va])
                p = np.clip(p, 0, None)
                if not np.isfinite(p).all():
                    raise ValueError(f"non-finite predictions: {f.name}")
                np.save(f, p)
                s = score(t, ok, p)
                b.log(f"DONE refresh {a.model} {sc} {prot} seed={seed} wall_s={time.time() - t0:.1f} "
                      f"r2log={s['r2_log']:.4f} medape={s['medape']:.4f} wmape={s['wmape']:.4f}")


def summarize():
    t, ok = data()
    rows = [dict(zip(("model", "scenario", "protocol", "seed"), f.stem.split("__")), **score(t, ok, np.load(f)))
            for f in OUT.glob("*.npy")]
    r = pd.DataFrame(rows).drop(columns="seed").groupby(["scenario", "protocol", "model"]).agg(["mean", "std", "size"])
    n = r[("r2_log", "size")].rename("n_seeds")
    r = r.drop(columns="size", level=1)
    r.columns = [f"{x}_{y}" for x, y in r.columns]
    r = r.join(n).sort_values(["scenario", "protocol", "medape_mean"])
    r.reset_index().to_csv(b.OUT / "refresh.csv", index=False, float_format="%.4f")
    print(r[[c for c in r if c.endswith("_mean")] + ["r2_log_std", "n_seeds"]].round(3).to_string())


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--model")
    p.add_argument("--scenarios", nargs="+", default=list(COLS))
    p.add_argument("--protocols", nargs="+", default=list(REF["PROTOKOLI"]))
    p.add_argument("--seeds", nargs="+", type=int, default=REF["SEMENA"])
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize()


if __name__ == "__main__":
    main()
