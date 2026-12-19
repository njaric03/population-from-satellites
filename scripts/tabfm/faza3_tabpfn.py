"""Phase 3 on TabPFN 3.5: do the neighbour country's cities improve city estimates?

Variants, added rows and seeds follow ext/faza3/faza3_gradovi_hgb.py; validation folds
come from faza3_foldovi.parquet. Features are already transformed in the input table.
Predictions are saved after every (zemlja, protokol, seme, varijanta), so a stopped
run continues where it left off.

    python faza3_tabpfn.py probe
    python faza3_tabpfn.py run
    python faza3_tabpfn.py summarize

Other inputs of the same format are chosen with arguments (defaults are phase 3 itself):

    python faza3_tabpfn.py run --tabela f3_cetvrti_tabela.parquet
        --foldovi f3_cetvrti_foldovi.parquet --izlaz faza3_cetvrti --zemlje HR
        --celina "Zagreb četvrt"
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from importlib import metadata

import numpy as np
import pandas as pd

import tabfm_bench as b

IN, OUT = b.HERE / "ext" / "faza3", b.OUT / "faza3"
PRED, LOG = OUT / "predikcije.parquet", OUT / "run_log.txt"
ATR = ["n_buildings", "roof_area_m2", "mean_bsize", "median_bsize", "std_bsize", "p90_bsize",
       "mean_nn_dist", "median_nn_dist", "mean_n_50m", "building_density", "area_km2",
       "mean_compact", "udeo_velikih", "built_fraction"]
GRAD, VELIKO = 50_000, 20_000
LEVELS, QCOLS = [0.1, 0.5, 0.9, 0.99], ["q10", "q50", "q90", "q99"]
KEY = ["zemlja", "protokol", "seme", "varijanta"]
ABD = ["A_sama", "B_plus_sused", "D_plus_gradovi_suseda"]
C = ["C_kontrola_sela"]
LIMIT_S = 90 * 60
TABELA, FOLDOVI, CELINA = "faza3_tabela.parquet", "faza3_foldovi.parquet", None
ZEMLJE, VARIJANTE = ["RS", "HR"], ABD + C


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def data():
    t = pd.read_parquet(IN / TABELA)
    f = pd.read_parquet(IN / FOLDOVI)
    assert TABELA != "faza3_tabela.parquet" or len(t) == 11448
    assert not t.duplicated(["zemlja", "nkey"]).any() and t[ATR + ["ylog"]].notna().all().all()
    assert np.allclose(t.ylog, np.log1p(t["pop"]))
    return t, f


def added_rows(X, variant, seed):
    veliki = X["pop"] >= VELIKO
    if variant == "A_sama":
        return None
    if variant == "B_plus_sused":
        return X
    if variant == "D_plus_gradovi_suseda":
        return X[veliki]
    sela = X[~veliki]
    return pd.concat([sela, sela.sample(int(veliki.sum()), replace=False, random_state=seed)],
                     ignore_index=True)


def fit_predict(tr, te, seed):
    m = b.tabpfn_factory(seed, "cuda").fit(tr[ATR].to_numpy("float64"), tr.ylog.to_numpy())
    # "mean" inside "main" is what the default predict() of the shared adapter returns.
    o = m.predict(te[ATR].to_numpy("float64"), output_type="main", quantiles=LEVELS)
    z = np.column_stack([o["mean"], *o["quantiles"]]).astype("float64")
    return np.clip(np.expm1(z), 0, None)


def combination(t, f, own, prot, seed, variant, only_fold=None):
    O = t[t.zemlja == own].reset_index(drop=True)
    X = t[t.zemlja != own].reset_index(drop=True)
    g = f[(f.zemlja == own) & (f.protokol == prot) & (f.seme == seed)]
    fold = O.nkey.map(g.set_index("nkey").fold).to_numpy()
    assert len(g) == len(O) and not np.isnan(fold).any()
    assert (O.groupby(prot).apply(lambda d: len(set(fold[d.index])), include_groups=False) == 1).all()
    extra = added_rows(X, variant, seed)
    P, n_tr = np.full((len(O), 1 + len(LEVELS)), np.nan), 0
    for k in range(5) if only_fold is None else [only_fold]:
        tr, va = O[fold != k], O[fold == k]
        if extra is not None:
            tr = pd.concat([tr, extra], ignore_index=True)
        n_tr = max(n_tr, len(tr))
        P[fold == k] = fit_predict(tr, va, seed)
    return O, P, n_tr


def spent():
    if not LOG.exists():
        return 0.0
    return sum(map(float, re.findall(r"DONE .* wall_s=([\d.]+)", LOG.read_text("utf-8"))))


def probe():
    import torch
    t, f = data()
    for own, variant in (("RS", "A_sama"), ("RS", "B_plus_sused"), ("HR", "B_plus_sused")):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        _, P, n = combination(t, f, own, "opstina", 0, variant, only_fold=0)
        ok = ~np.isnan(P[:, 0])
        print(f"PROBE {own} {variant} n_train={n} n_val={ok.sum()} s={time.time() - t0:.1f} "
              f"alloc={torch.cuda.max_memory_allocated() / 2**30:.2f} "
              f"reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} "
              f"monotone={(np.diff(P[ok, 1:], axis=1) >= 0).all()}", flush=True)


def run():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    t, f = data()
    vers = {p: metadata.version(p) for p in ("tabpfn", "torch", "numpy", "pandas")}
    log(f"INPUT {TABELA} {FOLDOVI} rows={len(t)} zemlje={ZEMLJE} varijante={VARIJANTE} celina={CELINA}")
    log(f"START tabpfn 3.5 gpu={torch.cuda.get_device_name(0)} versions={json.dumps(vers)}")
    done = pd.read_parquet(PRED) if PRED.exists() else None
    have = set() if done is None else set(done[KEY].drop_duplicates().itertuples(index=False, name=None))
    stages = [([0, 1, 2], ABD), ([0, 1, 2], C), ([3, 4], ABD + C)]
    for seeds, variants in stages:
        if seeds == [3, 4]:
            log(f"seeds 0-2 finished, total wall_so_far={spent():.0f}s, limit={LIMIT_S}s")
            if spent() >= LIMIT_S:
                log("SKIP seeds 3 and 4: over the limit")
                break
        for seed in seeds:
            for own in ZEMLJE:
                for prot in ("opstina", "visa"):
                    for v in variants:
                        if v not in VARIJANTE or (own, prot, seed, v) in have:
                            continue
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.time()
                        O, P, n_tr = combination(t, f, own, prot, seed, v)
                        if not np.isfinite(P).all():
                            raise ValueError(f"non-finite predictions: {own} {prot} {seed} {v}")
                        d = pd.DataFrame({"zemlja": own, "protokol": prot, "seme": seed, "varijanta": v,
                                          "nkey": O.nkey, "naselje": O.naselje, "pop": O["pop"],
                                          **dict(zip(["pred"] + QCOLS, P.T))})
                        done = d if done is None else pd.concat([done, d], ignore_index=True)
                        tmp = PRED.with_suffix(".tmp")
                        done.to_parquet(tmp, index=False)
                        os.replace(tmp, PRED)
                        s = score(d)
                        log(f"DONE {own} {prot} seed={seed} {v} wall_s={time.time() - t0:.1f} "
                            f"max_train={n_tr} vram={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                            f"zbir_gradovi={s['zbir_gradovi']:.4f} medape={s['medape_sve']:.4f}")
    log("RUN_END")
    summarize()


def score(d):
    big, pos = d["pop"] >= GRAD, d["pop"] > 0
    s = {"zbir_gradovi": d.pred[big].sum() / d["pop"][big].sum(),
         "medape_sve": ((d.pred - d["pop"]).abs() / d["pop"])[pos].median()}
    if CELINA:
        c = d[d.naselje.str.startswith(CELINA)]
        s |= {"celina_odnos": c.pred.sum() / c["pop"].sum(),
              "celina_u_q10_q90": c["pop"].between(c.q10, c.q90).mean(),
              "celina_ispod_q99": (c["pop"] <= c.q99).mean()}
    return pd.Series(s)


def per_row(d):
    c = d.copy()
    c["odnos"] = c.pred / c["pop"]
    c["sem_u"] = c["pop"].between(c.q10, c.q90)
    c["sem_ispod"] = c["pop"] <= c.q99
    q = c.groupby(["zemlja", "nkey", "naselje", "pop", "protokol", "varijanta"]).agg(
        n_semena=("seme", "size"), odnos=("odnos", "mean"), q10=("q10", "mean"), q50=("q50", "mean"),
        q90=("q90", "mean"), q99=("q99", "mean"), udeo_semena_u_q10_q90=("sem_u", "mean"),
        udeo_semena_ispod_q99=("sem_ispod", "mean")).reset_index()
    # Flags use the seed-mean quantiles; the udeo_ columns give the share of seeds.
    q["u_q10_q90"] = q["pop"].between(q.q10, q.q90)
    q["ispod_q99"] = q["pop"] <= q.q99
    return q.sort_values(["zemlja", "pop", "protokol", "varijanta"], ascending=[True, False, True, True])


def summarize():
    d = pd.read_parquet(PRED)
    s = d.groupby(KEY)[["naselje", "pop", "pred"] + QCOLS].apply(score).reset_index()
    g = s.groupby(["zemlja", "protokol", "varijanta"])[[c for c in s if c not in KEY]].agg(["mean", "std"])
    g.columns = [f"{m}_{'prosek' if a == 'mean' else 'sd'}" for m, a in g.columns]
    g["n_semena"] = s.groupby(["zemlja", "protokol", "varijanta"]).size()
    g.reset_index().to_csv(OUT / "rezultati.csv", index=False, float_format="%.5f")

    q = per_row(d[d["pop"] >= GRAD])
    q.to_csv(OUT / "gradovi.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    if CELINA:
        # Every row of the special unit, also the ones below GRAD.
        per_row(d[d.naselje.str.startswith(CELINA)]).to_csv(
            OUT / "celina.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(g.round(4).to_string())
    print(q.groupby(["zemlja", "protokol", "varijanta"])[["u_q10_q90", "ispod_q99"]].mean().round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("default", UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("komanda", choices=["probe", "run", "summarize"])
    ap.add_argument("--tabela", default=TABELA, help="file in ext/faza3")
    ap.add_argument("--foldovi", default=FOLDOVI, help="file in ext/faza3")
    ap.add_argument("--izlaz", default=OUT.name, help="folder in out")
    ap.add_argument("--zemlje", nargs="+", default=ZEMLJE, choices=ZEMLJE)
    ap.add_argument("--varijante", nargs="+", default=list("ABCD"), choices=list("ABCD"))
    ap.add_argument("--celina", help="prefix of naselje for the extra total in rezultati.csv")
    a = ap.parse_args()
    TABELA, FOLDOVI, ZEMLJE, CELINA = a.tabela, a.foldovi, a.zemlje, a.celina
    VARIJANTE = [v for v in ABD + C if v[0] in a.varijante]
    OUT = b.OUT / a.izlaz
    PRED, LOG = OUT / "predikcije.parquet", OUT / "run_log.txt"
    {"probe": probe, "run": run, "summarize": summarize}[a.komanda]()
