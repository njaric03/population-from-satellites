"""Tabular foundation models vs the GBM baseline, settlement population, Serbia.

Mirrors referenca/depopulation_bias.py: same rows, features, log1p target, folds,
seeds, metrics and ratio bins. Every (estimator, protocol, seed) prediction is saved
in out/parts, so a stopped run continues where it left off.

    python tabfm_bench.py run --model gbm
    python tabfm_bench.py run --model tabpfn --protocols opstina --seeds 0
    python tabfm_bench.py summarize
"""
import argparse
import ast
import importlib.util
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PARTS = OUT / "parts"
LOG = OUT / "run_log.txt"
os.environ.setdefault("HF_HOME", str(HERE / "hf"))
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_code():
    # Run only the constants and pure functions of the reference script, unchanged.
    # Its imports need matplotlib and the repo package, so they are skipped.
    cfg = load_file("ref_config", HERE / "referenca" / "config.py")
    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError:
        # cv.py imports it only for figures, which are never drawn here.
        import types
        sys.modules["matplotlib"] = types.ModuleType("matplotlib")
        sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")
        sys.modules["matplotlib.pyplot"].Figure = object
    cv = load_file("ref_cv", HERE / "referenca" / "cv.py")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    ns = dict(np=np, pd=pd, spearmanr=spearmanr, GroupKFold=GroupKFold, config=cfg,
              HistGradientBoostingRegressor=HistGradientBoostingRegressor,
              LinearRegression=LinearRegression, oof_metrics=cv.oof_metrics)
    want_f = {"seeded_folds", "make_model", "oof_predict", "ratio_rows", "evaluate",
              "summarize"}
    want_c = {"SEMENA", "N_FOLDOVA", "PROTOKOLI", "CFG_GBM", "GRANICE", "OZNAKE",
              "PRAG_PRECENJENO", "KLASA_VELICINE", "ATRIBUTI", "ADRESE"}
    path = HERE / "referenca" / "depopulation_bias.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in want_f)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in want_c)]
    exec(compile(ast.Module(keep, []), str(path), "exec"), ns)
    missing = (want_f | want_c) - ns.keys()
    if missing:
        raise RuntimeError(f"missing in the reference: {missing}")
    return ns


REF = reference_code()
FEATURES = {"footprints": REF["ATRIBUTI"],
            "footprints_addresses": REF["ATRIBUTI"] + REF["ADRESE"]}


def load_table():
    # Metrics use all 4720 rows, ratio tables the 4599 rows of `dep`, as in the reference.
    t = pd.read_csv(HERE / "naselja_otisci_popis_adrese.csv", encoding="utf-8-sig")
    for c in REF["config"].FP_LOG:
        t[c] = np.log1p(t[c].clip(lower=0))
    # Settlements absent from the address register are NaN in the reference, 0 in this CSV.
    absent = t.n_adresa == 0
    t.loc[absent, ["n_adresa", "n_ulica"]] = np.nan
    t["log_n_adresa"] = np.log1p(t.n_adresa)
    t["log_n_ulica"] = np.log1p(t.n_ulica)
    t["ylog"] = np.log1p(t["pop"])
    t = t.dropna(subset=REF["ATRIBUTI"]).reset_index(drop=True)
    dep = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    return t, dep


def tabpfn_factory(seed, device):
    from tabpfn import TabPFNRegressor
    path = HERE / "weights" / "tabpfn-v3.5-20260909.safetensors"   # copy of the local cache
    if not path.exists():
        raise FileNotFoundError(path)      # never trigger the licence flow from here
    return TabPFNRegressor(model_path=str(path), device=device, random_state=seed)


def tabicl_factory(seed, device):
    from tabicl import TabICLRegressor
    return TabICLRegressor(device=device, random_state=seed)


class TabDPT:
    def __init__(self, seed, device):
        from tabdpt import TabDPTRegressor
        self.seed, self.m = seed, TabDPTRegressor(
            device=device, use_flash=False, compile=False, verbose=False)
        # No flash attention kernel and no Triton on this Windows and Turing setup.

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X, seed=self.seed)


def tabldm_factory(seed, device):
    # float32: bfloat16 autocast is only emulated on Turing cards.
    from tabldm import TabLDMv2Regressor
    return TabLDMv2Regressor(random_state=seed, device=device, amp_dtype=None)


class LimiX:
    # Shipped regression config with all its pipelines; fit only stores the context.
    def __init__(self, seed, device):
        import torch
        from importlib import resources
        from huggingface_hub import hf_hub_download
        from inference.predictor import LimiXPredictor
        path = hf_hub_download("stable-ai/LimiX-2", "LimiX-2.ckpt",
                               revision="de07b679e74a41b50b9de18251a8fa245e537440")
        cfg = json.loads(resources.files("config").joinpath(
            "reg_default_noretrieval_v2.json").read_text(encoding="utf-8"))
        self.m = LimiXPredictor(device=torch.device(device), model_path=path,
                                inference_config=cfg, seed=seed)

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        out = self.m.predict(self.X, self.y, X, task_type="Regression")
        return out.cpu().numpy() if hasattr(out, "cpu") else out


class Mitra:
    # AutoGluon's MitraRegressor, called directly: TabularPredictor would hold rows out of
    # the context. Here the context at predict time is the whole training fold. When fine
    # tuning, 20% of the fold only drives early stopping of the weights.
    def __init__(self, seed, device, fine_tune):
        from autogluon.tabular.models.mitra.sklearn_interface import MitraRegressor
        self.seed = seed
        self.m = MitraRegressor(device=device, fine_tune=fine_tune, seed=seed, verbose=False)

    def fit(self, X, y):
        np.random.seed(self.seed)          # its train/validation split uses the global state
        self.m.fit(X, y)
        # The package halves the context after an OOM; never let that pass silently.
        cap = self.m.trainers[0].cfg.hyperparams["max_samples_support"]
        if cap < len(X):
            raise RuntimeError(f"Mitra cut the context to {cap} of {len(X)} rows after OOM")
        return self

    def predict(self, X):
        return self.m.predict(X)


MODELS = {
    "gbm": (None, "scikit-learn"),
    "tabpfn": (tabpfn_factory, "tabpfn"),
    "tabicl": (tabicl_factory, "tabicl"),
    "tabdpt": (TabDPT, "tabdpt"),
    "tabldm": (tabldm_factory, "tabldm"),
    "limix": (LimiX, "limix"),
    "mitra_zeroshot": (lambda s, d: Mitra(s, d, False), "autogluon.tabular"),
    "mitra_finetuned": (lambda s, d: Mitra(s, d, True), "autogluon.tabular"),
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(a):
    PARTS.mkdir(parents=True, exist_ok=True)
    t, dep = load_table()
    factory, package = MODELS[a.model]
    device, gpu = "cpu", "none"
    if a.model != "gbm":
        import torch
        device = a.device
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    vers = {}
    for p in (package, "torch", "scikit-learn", "numpy", "pandas"):
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    log(f"START {a.model} device={device} gpu={gpu} python={sys.version.split()[0]} "
        f"versions={json.dumps(vers)} rows={len(t)} dep={int(dep.sum())}")
    y = t["ylog"].to_numpy()
    for fs in a.features:
        est = f"{a.model}_{fs}"
        X = t[FEATURES[fs]].to_numpy("float64")
        for prot in a.protocols:
            for seed in a.seeds:
                part = PARTS / f"{est}__{prot}__{seed}.npy"
                if part.exists():
                    continue
                folds = REF["seeded_folds"](t, REF["PROTOKOLI"][prot], seed)
                if a.model != "gbm":
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                if a.model == "gbm":
                    pred = REF["oof_predict"](t, FEATURES[fs], folds, seed)
                else:
                    pred = np.full(len(t), np.nan)
                    for tr, va in folds:
                        m = factory(seed, device).fit(X[tr], y[tr])
                        pred[va] = np.expm1(np.asarray(m.predict(X[va]), "float64").ravel())
                        del m
                        torch.cuda.empty_cache()
                    pred = np.clip(pred, 0, None)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{est}: non-finite predictions")
                wall = time.time() - t0
                np.save(part, pred)
                vram = torch.cuda.max_memory_allocated() / 2**30 if a.model != "gbm" else 0
                met = REF["oof_metrics"](t["pop"].to_numpy("float64"), pred, t)
                log(f"DONE {est} {prot} seed={seed} device={device} wall_s={wall:.1f} "
                    f"peak_vram_gb={vram:.2f} r2log={met['oof_r2_log']:.4f} "
                    f"medape={met['oof_medape']:.4f}")


def summarize():
    t, dep = load_table()
    rows, preds = [], []
    for part in sorted(PARTS.glob("*.npy")):
        est, prot, seed = part.stem.split("__")
        pred = np.load(part)
        rows += [{"estimator": est, "deployable": "trend" not in est, "protocol": prot, **r}
                 for r in REF["evaluate"](t, dep, pred)]
        preds.append(pd.DataFrame({"naselje_maticni_broj": t.naselje_maticni_broj,
                                   "estimator": est, "protocol": prot, "seed": int(seed),
                                   "prediction": pred}))
    tidy = REF["summarize"](rows)
    tidy.to_csv(OUT / "tabfm_results.csv", index=False, float_format="%.4f")
    pd.concat(preds).to_parquet(OUT / "oof_predictions.parquet", index=False)
    print("rows", len(tidy), "parts", len(preds))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "summarize"])
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--features", nargs="+", default=list(FEATURES))
    p.add_argument("--protocols", nargs="+", default=list(REF["PROTOKOLI"]))
    p.add_argument("--seeds", nargs="+", type=int, default=REF["SEMENA"])
    a = p.parse_args()
    if a.command == "summarize":
        summarize()
    else:
        run(a)


if __name__ == "__main__":
    main()
