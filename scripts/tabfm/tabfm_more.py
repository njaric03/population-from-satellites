"""Extra models, feature sets and quantile checks on the folds of tabfm_bench.py.

    python tabfm_more.py --model kumo --features footprints footprints_addresses
    python tabfm_more.py --model gbm  --features fp_migration fpa_trend ...

Point predictions go to out/parts next to the main ones; quantiles to out/quantiles.
Feature suffixes: migration is net migration 2000-2019 per admin-2 unit, trend is the
2002-2011 census change (census side information, so not deployable without old censuses).
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import tabfm_bench as b

REF = b.REF
QDIR = b.OUT / "quantiles"
LEVELS = [0.05, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999]
GRID = np.arange(1, 1000) / 1000
MIG = ["mig_2000_2010", "mig_2011_2019"]
FP, FPA = b.FEATURES["footprints"], b.FEATURES["footprints_addresses"]
SETS = {**b.FEATURES, "fp_migration": FP + MIG, "fpa_migration": FPA + MIG,
        "fp_trend": FP + ["change_2002_2011"], "fpa_trend": FPA + ["change_2002_2011"],
        "fpa_trend_migration": FPA + ["change_2002_2011"] + MIG}


def load_table():
    t, dep = b.load_table()
    m = pd.read_csv(b.HERE / "ext" / "migration_features.csv")
    out = t.merge(m, on="naselje_maticni_broj", how="left", validate="one_to_one")
    assert (out.naselje_maticni_broj.values == t.naselje_maticni_broj.values).all()
    return out, dep


def kumo(seed, Xtr, ytr, Xte):
    import torch
    from sdm.models import KumoTabular
    if not hasattr(kumo, "m"):
        kumo.m = KumoTabular(task="regression", device="cuda").eval()
    f = dict(dtype=torch.float32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kumo.m.fit(torch.as_tensor(Xtr, **f), torch.as_tensor(ytr, **f).reshape(-1, 1),
               generator=gen)
    with torch.no_grad():
        q = kumo.m.predict(torch.as_tensor(Xte, **f)).to_pandas().to_numpy("float64")
    assert q.shape == (len(Xte), 999), q.shape
    return q.mean(1), q


def causilo(seed, Xtr, ytr, Xte):
    from causilo import CausiloRegressor
    m = CausiloRegressor(random_state=seed, device="cuda").fit(Xtr, ytr)
    q = np.asarray(m.predict(Xte, output_type="quantiles", quantiles=list(GRID)), "float64")
    q = q if q.shape[0] == len(Xte) else q.T
    return q.mean(1), q


def tabldm(seed, Xtr, ytr, Xte):
    m = b.tabldm_factory(seed, "cuda").fit(Xtr, ytr)
    q = np.asarray(m._predict_table(Xte), "float64")
    assert q.shape == (len(Xte), 999), q.shape
    return q.mean(1), q


def tabpfn(seed, Xtr, ytr, Xte):
    m = b.tabpfn_factory(seed, "cuda").fit(Xtr, ytr)
    o = m.predict(Xte, output_type="main", quantiles=LEVELS)
    return np.asarray(o["mean"], "float64"), np.stack(o["quantiles"], 1).astype("float64")


def tabicl(seed, Xtr, ytr, Xte):
    m = b.tabicl_factory(seed, "cuda").fit(Xtr, ytr)
    q = np.asarray(m.predict(Xte, output_type="quantiles", alphas=LEVELS), "float64")
    return np.asarray(m.predict(Xte), "float64"), q


def chunked_sdpa(q, k, v, budget=60_000_000):
    # Same result as full attention: softmax runs per query row, so blocks of sequences and
    # of query rows are independent. Needed because the math kernel wants 3.7 GB at once.
    import torch
    from torch.utils.checkpoint import checkpoint
    n_seq, heads, n_q, _ = q.shape
    n_k = k.shape[2]
    if n_seq * heads * n_q * n_k <= budget:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)
    f = torch.nn.functional.scaled_dot_product_attention
    rows = max(1, budget // (heads * n_k))
    seqs = max(1, rows // n_q)
    rows = min(rows, n_q)
    out = []
    for i in range(0, n_seq, seqs):
        qi, ki, vi = q[i:i + seqs], k[i:i + seqs], v[i:i + seqs]
        blocks = [checkpoint(f, qi[:, :, j:j + rows], ki, vi, use_reentrant=False)
                  if torch.is_grad_enabled() else f(qi[:, :, j:j + rows], ki, vi)
                  for j in range(0, n_q, rows)]
        out.append(torch.cat(blocks, 2))
    return torch.cat(out, 0)


def _mitra(seed, Xtr, ytr, Xte, fine_tune):
    import types
    import torch
    from autogluon.tabular.models.mitra._internal.models import tab2d
    if not isinstance(tab2d.F, types.SimpleNamespace):
        tab2d.F = types.SimpleNamespace(**{**vars(torch.nn.functional),
                                           "scaled_dot_product_attention": chunked_sdpa})
    return np.asarray(b.Mitra(seed, "cuda", fine_tune).fit(Xtr, ytr).predict(Xte)), None


def mitra_zeroshot(seed, Xtr, ytr, Xte):
    return _mitra(seed, Xtr, ytr, Xte, False)


def mitra_finetuned(seed, Xtr, ytr, Xte):
    return _mitra(seed, Xtr, ytr, Xte, True)


def gbm(seed, Xtr, ytr, Xte):
    return REF["make_model"](["a", "b"], seed).fit(Xtr, ytr).predict(Xte), None


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--features", nargs="+", choices=list(SETS), required=True)
    p.add_argument("--protocols", nargs="+", default=list(REF["PROTOKOLI"]))
    p.add_argument("--seeds", nargs="+", type=int, default=REF["SEMENA"])
    p.add_argument("--only-quantiles", action="store_true",
                   help="point predictions already exist; store quantiles only")
    a = p.parse_args()
    fn = globals()[a.model]
    QDIR.mkdir(parents=True, exist_ok=True)
    t, _ = load_table()
    y = t["ylog"].to_numpy()
    if a.model != "gbm":
        import torch
        from importlib import metadata
        pkg = {"kumo": "structured-data-models", "mitra_zeroshot": "autogluon.tabular",
               "mitra_finetuned": "autogluon.tabular"}.get(a.model, a.model)
        try:
            v = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v = "?"
        b.log(f"START more {a.model} {pkg}={v} torch={torch.__version__}")
    for fs in a.features:
        X = t[SETS[fs]].to_numpy("float64")
        for prot in a.protocols:
            for seed in a.seeds:
                stem = f"{a.model}_{fs}__{prot}__{seed}"
                part, qpart = b.PARTS / f"{stem}.npy", QDIR / f"{stem}.npy"
                if (qpart if a.only_quantiles else part).exists():
                    continue
                pred, qs, t0 = np.full(len(t), np.nan), np.full((len(t), len(LEVELS)), np.nan), time.time()
                for tr, va in REF["seeded_folds"](t, REF["PROTOKOLI"][prot], seed):
                    mean, q = fn(seed, X[tr], y[tr], X[va])
                    pred[va] = np.expm1(np.ravel(mean))
                    if q is not None:
                        if q.shape[1] == 999:
                            q = np.stack([q[:, int(round(l * 1000)) - 1] for l in LEVELS], 1)
                        assert q.shape == (len(va), len(LEVELS)), q.shape
                        qs[va] = np.expm1(q)
                    if a.model != "gbm":
                        torch.cuda.empty_cache()
                pred = np.clip(pred, 0, None)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{stem}: non-finite predictions")
                if not a.only_quantiles:
                    np.save(part, pred)
                if np.isfinite(qs).all():
                    np.save(qpart, qs)
                m = REF["oof_metrics"](t["pop"].to_numpy("float64"), pred, t)
                b.log(f"DONE {a.model}_{fs} {prot} seed={seed} wall_s={time.time() - t0:.1f} "
                      f"r2log={m['oof_r2_log']:.4f} medape={m['oof_medape']:.4f} "
                      f"wmape={m['oof_wmape']:.4f}")


if __name__ == "__main__":
    main()
