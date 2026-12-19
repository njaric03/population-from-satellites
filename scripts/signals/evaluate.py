import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts import config
from scripts.analysis import depopulation_bias as db
from scripts.signals.common import KEY

# Adds each census-independent signal group to the 14 footprint features and runs the
# exact protocol of analysis.depopulation_bias (same table, filters, seeded GroupKFold,
# GBM config, metrics and ratio bins). Writes a tidy table in the same layout as
# results/depopulation_bias.csv, a Spearman table and one figure.

FEATURE_FILES = {
    "ghsl": "ghsl_features.csv",
    "nl": "nightlight_features.csv",
    "s2": "s2_ndvi_features.csv",
}

GHSL_STATIC = ["ghs_log_s_2020", "ghs_log_v_2020", "ghs_res_share_s_2020",
               "ghs_res_share_v_2020", "ghs_height_vs", "ghs_height_agbh",
               "ghs_s_per_roof", "ghs_v_per_roof"]
GHSL_GROWTH = ["ghs_growth_2000_2020", "ghs_growth_1990_2000", "ghs_growth_1975_1990",
               "ghs_new_share_2010_2020", "ghs_old_share_1975", "ghs_res_growth_2000_2020"]
NL_LEVEL = ["nl_log_sum_1416", "nl_mean_1416", "nl_lit_share_1416", "nl_per_building",
            "nl_per_roof_1000m2"]
NL_TREND = ["nl_trend_viirs_1213_1516", "nl_trend_dmsp_2000_2011", "nl_log_dmsp_2011"]
S2 = ["s2_ndvi_built_mean", "s2_ndvi_built_std", "s2_ndvi_built_p90", "s2_ndvi_ring_mean",
      "s2_ndvi_built_minus_ring"]

# single-feature additions, to see which column of the strongest groups carries the change
SINGLES = ["ghs_log_s_2020", "ghs_s_per_roof", "ghs_height_agbh", "ghs_growth_1990_2000",
           "nl_mean_1416", "nl_lit_share_1416"]

OUT_SPEARMAN = config.SIGNALS_OUT / "occupancy_signals_spearman.csv"
OUT_OOF = config.SIGNALS_OUT / "occupancy_signals_oof_gbm_footprints.csv"
NOISE_SEED_OFFSET = 1000


def feature_groups(available: set[str]) -> list[tuple[str, list[str]]]:
    groups = [("ghsl_static", GHSL_STATIC), ("ghsl_growth", GHSL_GROWTH),
              ("ghsl_all", GHSL_STATIC + GHSL_GROWTH),
              ("nightlights_level", NL_LEVEL), ("nightlights_trend", NL_TREND),
              ("nightlights_all", NL_LEVEL + NL_TREND)]
    if set(S2) <= available:
        groups.append(("s2_ndvi", S2))
    combined = [c for n, cols in groups if n in ("ghsl_all", "nightlights_all", "s2_ndvi")
                for c in cols]
    groups.append(("all_signals", combined))
    return groups


def load_table() -> tuple[pd.DataFrame, list[str]]:
    t = db.build_key_table()
    cols = []
    for _, fname in FEATURE_FILES.items():
        p = config.SIGNALS_OUT / fname
        if not p.exists():
            print("missing (skipped):", p)
            continue
        f = pd.read_csv(p)
        cols += [c for c in f.columns if c != KEY]
        t = t.merge(f, on=KEY, how="left", validate="one_to_one")
    t = t.dropna(subset=db.ATRIBUTI).reset_index(drop=True)
    return t, cols


def add_noise(t: pd.DataFrame, k: int, seed: int) -> list[str]:
    rng = np.random.default_rng(NOISE_SEED_OFFSET + seed)
    names = [f"noise_{i:02d}" for i in range(k)]
    t[names] = rng.standard_normal((len(t), k))   # overwritten each seed
    return names


def spearman_table(t: pd.DataFrame, dep: np.ndarray, cols: list[str],
                   resid: np.ndarray) -> pd.DataFrame:
    # rho of each feature (and of the GBM log residual) with the census change variables,
    # on the depopulation subset; n counts pairs without NaN.
    d = t[dep].assign(gbm_footprints_log_residual=resid[dep])
    rows = []
    targets = ["change_2011_2022", "change_2002_2011", "share_unoccupied",
               "gbm_footprints_log_residual"]
    for c in cols + ["gbm_footprints_log_residual"]:
        for tgt in targets:
            if c == tgt:
                continue
            ok = d[c].notna() & d[tgt].notna() & np.isfinite(d[c]) & np.isfinite(d[tgt])
            rho = spearmanr(d.loc[ok, c], d.loc[ok, tgt]).statistic
            rows.append({"feature": c, "target": tgt, "spearman_rho": rho, "n": int(ok.sum())})
    return pd.DataFrame(rows)


def plot(tidy: pd.DataFrame, names: list[str]) -> None:
    s = tidy[(tidy.analysis == "ratio_by_change_2002_2011") & (tidy.subset == "all")
             & (tidy.stat == "median_ratio") & (tidy.protocol == "opstina")]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(db.OZNAKE))
    colors = plt.get_cmap("tab20").colors
    for i, ime in enumerate(names):
        v = s[s.estimator == ime].set_index("bin").reindex(db.OZNAKE)
        style = {"ls": "--"} if ime.startswith(("noise", "UB")) else {}
        lw = 2.5 if ime == "gbm_footprints" else 1.2
        ax.errorbar(x, v["mean"], yerr=v["std"].fillna(0), marker="o", capsize=3,
                    label=ime, lw=lw, color="black" if ime == "gbm_footprints" else colors[i],
                    **style)
    ax.axhline(1, color="black", lw=1, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(db.OZNAKE)
    ax.set_xlabel("Prior population change 2002 to 2011 (census)")
    ax.set_ylabel("Median estimate / census 2022")
    n = s.drop_duplicates("bin").set_index("bin")["n"].reindex(db.OZNAKE)
    for xi, ni in zip(x, n):
        ax.annotate(f"n={int(ni)}", (xi, 0.02), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=8, color="gray")
    ax.set_title("GBM footprints + signal group, GroupKFold by municipality, 5 seeds")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(config.OCCUPANCY_SIGNALS_FIG, dpi=150)
    print("WROTE", config.OCCUPANCY_SIGNALS_FIG)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t, cols = load_table()
    groups = feature_groups(set(cols))
    used = sorted({c for _, g in groups for c in g})
    print(f"settlements: {len(t)} | signal columns: {len(used)}")
    for c in used:
        print(f"  {c:28s} non-missing {int(t[c].notna().sum())}")
    dep = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    print("depopulation subset:", int(dep.sum()))
    k_noise = max(len(g) for _, g in groups)
    k_small = len(GHSL_STATIC)

    # int inputs: footprints + that many pure-noise columns, redrawn per seed
    models = [("gbm_footprints", db.ATRIBUTI)]
    models += [(f"gbm_footprints_{n}", db.ATRIBUTI + g) for n, g in groups]
    models += [(f"gbm_footprints_single_{c}", db.ATRIBUTI + [c]) for c in SINGLES]
    models += [(f"noise_{k_noise}", k_noise), (f"noise_{k_small}", k_small),
               ("UB_gbm_footprints_dw_occupied", db.ATRIBUTI + ["log_dw_occupied"])]

    rows, oof = [], {}
    for protocol, group_col in db.PROTOKOLI.items():
        for seed in db.SEMENA:
            folds = db.seeded_folds(t, group_col, seed)
            noise_cols = add_noise(t, k_noise, seed)
            for name, inputs in models:
                x = db.ATRIBUTI + noise_cols[:inputs] if isinstance(inputs, int) else inputs
                pred = db.oof_predict(t, x, folds, seed)
                oof.setdefault((name, protocol), []).append(pred)
                rows.extend({"estimator": name, "deployable": not name.startswith("UB"),
                             "protocol": protocol, **r} for r in db.evaluate(t, dep, pred))
            print(f"{protocol} seed {seed} done", flush=True)

    tidy = db.summarize(rows)
    tidy.to_csv(config.OCCUPANCY_SIGNALS, index=False, float_format="%.4f")
    print("WROTE", config.OCCUPANCY_SIGNALS, "| rows", len(tidy))

    base = np.mean(oof[("gbm_footprints", "opstina")], axis=0)
    resid = np.log1p(base) - t["ylog"].to_numpy()
    pd.DataFrame({KEY: t[KEY], "pop": t["pop"], "oof_mean_opstina": base,
                  "log_residual": resid}).to_csv(OUT_OOF, index=False, float_format="%.4f")
    sp = spearman_table(t, dep, used, resid)
    sp.to_csv(OUT_SPEARMAN, index=False, float_format="%.4f")
    print("WROTE", OUT_SPEARMAN)

    # --- print ---
    pd.set_option("display.width", 250)
    met = tidy[(tidy.analysis == "metrics") & tidy.stat.isin(["oof_r2_log", "oof_medape"])]
    m = met.pivot_table(index="estimator", columns=["stat", "protocol"],
                        values=["mean", "std"], sort=False)
    print("\nmetrics (mean, std over 5 seeds):")
    print(m.to_string(float_format=lambda v: f"{v:.3f}"))
    for an in ("ratio_by_change_2002_2011", "ratio_by_change_2011_2022"):
        for stat in ("median_ratio", "share_over_1.5"):
            for protocol in db.PROTOKOLI:
                db.show(tidy, an, "all", stat, protocol)
    print("\nSpearman:")
    print(sp.pivot(index="feature", columns="target", values="spearman_rho")
          .to_string(float_format=lambda v: f"{v:.3f}"))

    plot(tidy, [n for n, _ in models if "_single_" not in n])



if __name__ == "__main__":
    main()
