import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from scripts import config
from scripts.preprocessing.build_labels import load_rpj, merge_labels

# core/__init__ uvozi torch (data, train), a ovde treba samo core/cv.py; analiza ide na
# CPU masini bez torch-a, pa se modul ucitava direktno iz fajla
_spec = importlib.util.spec_from_file_location("core_cv", config.KOREN / "core" / "cv.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)
STRATUM_OZNAKE, make_folds, oof_metrics = cv.STRATUM_OZNAKE, cv.make_folds, cv.oof_metrics

# Da li procena iz otisaka zgrada precenjuje naselja koja su izgubila stanovnike (zgrade
# ostaju, ljudi odlaze), i da li isto rade gotovi grid proizvodi. Svi procenjivaci se
# mere istim oof_metrics na istim naseljima; trenirani modeli daju OOF predikcije pod
# dva protokola podele i pet semena.

SEMENA = [0, 1, 2, 3, 4]
N_FOLDOVA = 5
PROTOKOLI = {"opstina": "opstina_maticni_broj", "okrug": "okrug_sifra"}

# isti hiperparametri kao CFG_GBM u 03_footprint_train, bez podesavanja na foldovima.
# Bez early stopping-a i uzorkovanja HGB je deterministican, pa seme menja samo foldove.
CFG_GBM = {"max_iter": 400, "learning_rate": 0.05, "max_depth": 6, "l2_regularization": 1.0}

# promena broja stanovnika, levo zatvoreni intervali
GRANICE = [-np.inf, -0.4, -0.3, -0.2, -0.1, 0.0, np.inf]
OZNAKE = ["< -40%", "-40..-30%", "-30..-20%", "-20..-10%", "-10..0%", ">= 0%"]
PRAG_PRECENJENO = 1.5        # procena vise od 50% iznad popisa
KLASA_VELICINE = (100, 500)  # uza analiza: sela 100 do 500 stanovnika

ATRIBUTI = config.FP_ATRIBUTI
ADRESE = ["log_n_adresa", "log_n_ulica"]

# (ime, ulazi, upotrebljivo bez popisa); gornje granice koriste podatke sa strane popisa
MODELI = [
    ("lin_n_buildings", ["n_buildings"], True),
    ("lin_roof_area", ["roof_area_m2"], True),
    ("gbm_footprints", ATRIBUTI, True),
    ("gbm_footprints_addresses", ATRIBUTI + ADRESE, True),
    ("UB_gbm_footprints_change_2002_2011", ATRIBUTI + ["change_2002_2011"], False),
    ("UB_gbm_footprints_dw_occupied", ATRIBUTI + ["log_dw_occupied"], False),
]
# WorldPop R2025A za Srbiju prati popis 2022 skoro do naselja (vidi sanity provere), pa
# nije nezavisan od labele; ostaje u tabeli kao referenca, ne kao baseline
GRID = [("worldpop_2022", "wp_2022", False), ("ghs_2020", "ghs_2020", True),
        ("ghs_2022_interp", "ghs_2022_interp", True)]

SPOT = [802824, 792047]      # Novi Sad, Nis (Medijana); selo se bira po imenu ispod
SPOT_SELO = ("БАРАЈЕВО", "АРНАЈЕВО")


def build_key_table() -> pd.DataFrame:
    # Otisci + popis extra + adrese + grid proizvodi, po maticnom broju naselja. Popis
    # extra nema maticni broj, pa ide kroz isto spajanje kao build_labels; umesto pop se
    # provlaci broj reda, a pop se posle proverava kao zastita.
    extra = pd.read_csv(config.NASELJE_POPIS_EXTRA, encoding="utf-8-sig")
    if extra.duplicated(["k_op", "k_na"]).any():
        raise ValueError("popis extra: dupli (k_op, k_na)")
    rzs = extra[["opstina", "naselje", "k_op", "k_na"]].assign(pop=np.arange(len(extra)))
    g = merge_labels(rzs, load_rpj())
    print("spajanje popis extra -> RPJ:", {s: int((g.stage == s).sum()) for s in (0, 1, 2, 3)})
    if g["pop"].isna().any():
        raise ValueError(f"{int(g['pop'].isna().sum())} RPJ naselja bez reda u popisu extra")
    kljuc = g[["naselje_maticni_broj", "stage"]].assign(_red=g["pop"].astype(int).values)
    if kljuc._red.duplicated().any():
        raise ValueError("dva RPJ naselja spojena na isti red popisa extra")
    kljuc = kljuc.join(extra.drop(columns=["opstina", "naselje"]), on="_red")

    fp = pd.read_parquet(config.NASELJE_FOOTPRINTS).drop(columns=["stage"], errors="ignore")
    t = fp.merge(kljuc, on="naselje_maticni_broj", how="left", validate="one_to_one")
    razlika = t["pop"] != t["pop_2022"]
    print(f"otisci: {len(fp)} | spojeno sa popisom extra: {int(t._red.notna().sum())}"
          f" | pop != pop_2022: {int(razlika.sum())}")
    if razlika.any():
        raise ValueError("pop iz otisaka i pop_2022 iz popisa extra se ne slazu")

    adr = pd.read_csv(config.RZS_ADRESE, encoding="utf-8-sig")[
        ["naselje_maticni_broj", "n_adresa", "n_ulica"]]
    t = t.merge(adr, on="naselje_maticni_broj", how="left", validate="one_to_one")
    print("bez adresa u registru:", int(t.n_adresa.isna().sum()), "(ostaje NaN)")
    grid = pd.read_csv(config.NASELJE_GRIDDED)
    t = t.merge(grid, on="naselje_maticni_broj", how="left", validate="one_to_one")

    # isti log1p kao u 03_footprint_train; za stabla je monoton, za linearne nije
    for c in config.FP_LOG:
        t[c] = np.log1p(t[c].clip(lower=0))
    t["log_n_adresa"] = np.log1p(t.n_adresa)
    t["log_n_ulica"] = np.log1p(t.n_ulica)
    t["log_dw_occupied"] = np.log1p(t.dw_occupied.astype("float64"))
    t["ylog"] = np.log1p(t["pop"])
    return t


def seeded_folds(df: pd.DataFrame, group_col: str, seed: int) -> list[tuple]:
    # GroupKFold sa izmesanim grupama po semenu; vraca (train, val) indekse i proverava
    # curenje grupa i da je svako naselje tacno jednom u validaciji.
    gkf = GroupKFold(n_splits=N_FOLDOVA, shuffle=True, random_state=seed)
    folds = list(gkf.split(df, groups=df[group_col]))
    for i, (tr, va) in enumerate(folds):
        preklop = set(df[group_col].iloc[tr]) & set(df[group_col].iloc[va])
        if preklop:
            raise ValueError(f"curenje u foldu {i}: {len(preklop)} grupa '{group_col}'")
    videno = np.sort(np.concatenate([va for _, va in folds]))
    if not np.array_equal(videno, np.arange(len(df))):
        raise ValueError("validacioni delovi ne pokrivaju svako naselje tacno jednom")
    return folds


def make_model(ulazi: list[str], seed: int):
    # Jedan ulaz: log-log linearna regresija; vise ulaza: GBM.
    if len(ulazi) == 1:
        return LinearRegression()
    return HistGradientBoostingRegressor(**CFG_GBM, random_state=seed)


def oof_predict(df: pd.DataFrame, ulazi: list[str], folds: list[tuple], seed: int) -> np.ndarray:
    # OOF predikcija u stanovnicima; model uci log1p(pop).
    pred = np.full(len(df), np.nan)
    X, y = df[ulazi].to_numpy("float64"), df["ylog"].to_numpy()
    for tr, va in folds:
        model = make_model(ulazi, seed).fit(X[tr], y[tr])
        pred[va] = np.expm1(model.predict(X[va]))
    return np.clip(pred, 0, None)


def ratio_rows(df: pd.DataFrame, pred: np.ndarray) -> list[dict]:
    # Odnos procena / popis po binovima promene (2011-2022 i raniji trend 2002-2011),
    # za sva naselja i za klasu 100-500; plus Spearman. df je vec filtriran.
    odnos = pred / df["pop_2022"].to_numpy("float64")
    redovi = []
    lo, hi = KLASA_VELICINE
    for podskup, maska in (("all", np.ones(len(df), bool)),
                           (f"pop_{lo}_{hi}", df["pop_2022"].between(lo, hi - 1).to_numpy())):
        for promena in ("change_2011_2022", "change_2002_2011"):
            binovi = pd.cut(df[promena], GRANICE, right=False, labels=OZNAKE)
            for oznaka in OZNAKE:
                u_binu = maska & (binovi == oznaka).to_numpy()
                if not u_binu.any():
                    continue
                for stat, v in (("median_ratio", np.median(odnos[u_binu])),
                                ("share_over_1.5", np.mean(odnos[u_binu] > PRAG_PRECENJENO))):
                    redovi.append({"analysis": f"ratio_by_{promena}", "subset": podskup,
                                   "bin": oznaka, "stat": stat, "value": v,
                                   "n": int(u_binu.sum())})
            ima = maska & df[promena].notna().to_numpy()
            rho = spearmanr(odnos[ima], df[promena].to_numpy()[ima]).statistic
            redovi.append({"analysis": "spearman_ratio", "subset": podskup, "bin": promena,
                           "stat": "spearman_rho", "value": rho, "n": int(ima.sum())})
    return redovi


def evaluate(df: pd.DataFrame, dep: np.ndarray, pred: np.ndarray) -> list[dict]:
    # Metrike na svim naseljima + analiza depopulacije na podskupu dep.
    m = oof_metrics(df["pop"].to_numpy("float64"), pred, df)
    redovi = [{"analysis": "metrics", "subset": "all", "bin": "", "stat": k, "value": v,
               "n": len(df)} for k, v in m.items()]
    return redovi + ratio_rows(df[dep].reset_index(drop=True), pred[dep])


def summarize(redovi: list[dict]) -> pd.DataFrame:
    # Prosek i std preko semena, jedan red po (procenjivac, protokol, analiza, ...).
    r = pd.DataFrame(redovi)
    kljuc = ["estimator", "deployable", "protocol", "analysis", "subset", "bin", "stat"]
    return (r.groupby(kljuc, sort=False)
            .agg(mean=("value", "mean"), std=("value", "std"), n_seeds=("value", "size"),
                 n=("n", "first"))
            .reset_index())


def show(tidy: pd.DataFrame, analysis: str, subset: str, stat: str, protocol: str) -> None:
    # Pivot: procenjivaci u redovima, binovi u kolonama.
    s = tidy[(tidy.analysis == analysis) & (tidy.subset == subset) & (tidy.stat == stat)
             & tidy.protocol.isin([protocol, "none"])]
    tab = s.pivot(index="estimator", columns="bin", values="mean")
    tab = tab.reindex(index=list(dict.fromkeys(s.estimator)), columns=OZNAKE)
    n = s.drop_duplicates("bin").set_index("bin")["n"].reindex(OZNAKE)
    print(f"\n{stat} | {analysis} | {subset} | protokol {protocol} (n po binu: "
          f"{', '.join(str(int(x)) if pd.notna(x) else '-' for x in n)})")
    print(tab.to_string(float_format=lambda x: f"{x:.2f}"))


def plot_ratio(tidy: pd.DataFrame) -> None:
    # Medijana procena/popis po binu promene 2011-2022, protokol opstina.
    linije = [("worldpop_2022", "WorldPop 2022 (census-fitted)"),
              ("ghs_2022_interp", "GHS-POP 2022 (interpolated)"),
              ("gbm_footprints", "GBM, footprints"),
              ("gbm_footprints_addresses", "GBM, footprints + addresses"),
              ("UB_gbm_footprints_dw_occupied", "Upper bound: + occupied dwellings (census)")]
    s = tidy[(tidy.analysis == "ratio_by_change_2011_2022") & (tidy.subset == "all")
             & (tidy.stat == "median_ratio") & tidy.protocol.isin(["opstina", "none"])]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(OZNAKE))
    for ime, oznaka in linije:
        v = s[s.estimator == ime].set_index("bin").reindex(OZNAKE)
        ax.errorbar(x, v["mean"], yerr=v["std"].fillna(0), marker="o", capsize=3, label=oznaka)
    ax.axhline(1, color="black", lw=1, ls="--")
    ax.set_yscale("log")
    podeoci = [0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
    ax.set_yticks(podeoci)
    ax.set_yticklabels([f"{p:g}" for p in podeoci])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels(OZNAKE)
    ax.set_xlabel("Population change 2011 to 2022 (census)")
    ax.set_ylabel("Median estimate / census 2022 (log scale)")
    n = s.drop_duplicates("bin").set_index("bin")["n"].reindex(OZNAKE)
    for xi, ni in zip(x, n):
        ax.annotate(f"n={int(ni)}", (xi, 0.02), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=8, color="gray")
    ax.set_title("Estimates by recent population change (settlements, GroupKFold by municipality)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    config.ensure_dirs(config.FIGURES)
    fig.savefig(config.DEPOPULACIJA_FIG, dpi=150)
    print("WROTE", config.DEPOPULACIJA_FIG)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t = build_key_table()
    n0 = len(t)
    t = t.dropna(subset=ATRIBUTI).reset_index(drop=True)
    print(f"naselja: {n0} | sa svim atributima otisaka: {len(t)} | opstina "
          f"{t.opstina_maticni_broj.nunique()} | okruga {t.okrug_sifra.nunique()}")

    dep = (~t.boycott_2011.astype(bool) & (t.pop_2011 > 0) & (t.pop_2022 > 0)).to_numpy()
    print(f"depopulacioni podskup: bez bojkota {int((~t.boycott_2011.astype(bool)).sum())}"
          f" | + pop_2011 > 0: {int((~t.boycott_2011.astype(bool) & (t.pop_2011 > 0)).sum())}"
          f" | + pop_2022 > 0: {int(dep.sum())}"
          f" | sa change_2002_2011: {int((dep & t.change_2002_2011.notna()).sum())}")

    redovi, oof = [], {}

    def add(ime, deployable, protokol, rr):
        redovi.extend({"estimator": ime, "deployable": deployable, "protocol": protokol, **r}
                      for r in rr)

    for ime, kolona, deployable in GRID:
        pred = t[kolona].to_numpy("float64")
        oof[(ime, "none")] = pred
        add(ime, deployable, "none", evaluate(t, dep, pred))

    for protokol, grupa in PROTOKOLI.items():
        for seed in SEMENA:
            folds = seeded_folds(t, grupa, seed)        # baca gresku ako grupa curi
            for ime, ulazi, deployable in MODELI:
                pred = oof_predict(t, ulazi, folds, seed)
                oof.setdefault((ime, protokol), []).append(pred)
                add(ime, deployable, protokol, evaluate(t, dep, pred))
        print(f"protokol {protokol}: {len(SEMENA)} semena x {N_FOLDOVA} foldova bez curenja "
              f"grupa '{grupa}' ({t[grupa].nunique()} grupa) | {len(MODELI)} modela")

    tidy = summarize(redovi)
    config.ensure_dirs(config.RESULTS)
    tidy.to_csv(config.DEPOPULACIJA, index=False, float_format="%.4f")
    print("WROTE", config.DEPOPULACIJA, "| rows:", len(tidy))

    # --- ispis ---
    pd.set_option("display.width", 250)
    met = tidy[tidy.analysis == "metrics"]
    kolone = ["oof_r2_log", "oof_medape", "oof_wmape", "oof_bias", "oof_opstina_r2_log",
              *[f"oof_medape_{o}" for o in STRATUM_OZNAKE]]
    sredina = met.pivot_table(index=["estimator", "protocol"], columns="stat", values="mean",
                              sort=False)[kolone]
    rasipanje = met.pivot_table(index=["estimator", "protocol"], columns="stat", values="std",
                                sort=False, dropna=False)[kolone].reindex(sredina.index)
    prikaz = sredina.map(lambda x: f"{x:.3f}") + rasipanje.map(
        lambda x: "" if pd.isna(x) else f" \u00b1{x:.3f}")
    print(f"\nmetrike na {len(t)} naselja (prosek \u00b1 std preko {len(SEMENA)} semena):")
    print(prikaz.to_string())

    for protokol in PROTOKOLI:
        show(tidy, "ratio_by_change_2011_2022", "all", "median_ratio", protokol)
    show(tidy, "ratio_by_change_2011_2022", "all", "share_over_1.5", "opstina")
    show(tidy, "ratio_by_change_2002_2011", "all", "median_ratio", "opstina")
    show(tidy, "ratio_by_change_2002_2011", "all", "share_over_1.5", "opstina")
    lo, hi = KLASA_VELICINE
    show(tidy, "ratio_by_change_2011_2022", f"pop_{lo}_{hi}", "median_ratio", "opstina")
    show(tidy, "ratio_by_change_2002_2011", f"pop_{lo}_{hi}", "median_ratio", "opstina")

    sp = tidy[tidy.analysis == "spearman_ratio"]
    sp = sp.pivot_table(index=["estimator", "protocol"], columns=["subset", "bin"],
                        values="mean", sort=False)
    print("\nSpearman rho(procena/popis, promena):")
    print(sp.to_string(float_format=lambda x: f"{x:.3f}"))

    plot_ratio(tidy)

    # --- sanity provere ---
    print("\nprovera: GBM otisci na core.cv.make_folds (nemesano, protokol iz README):",
          end=" ")
    po_redu = pd.Series(np.arange(len(t)), index=t.naselje_maticni_broj)
    folds = [(po_redu[tr.naselje_maticni_broj].to_numpy(), po_redu[va.naselje_maticni_broj].to_numpy())
             for tr, va in make_folds(t)]
    pred = oof_predict(t, ATRIBUTI, folds, 42)
    print(f"R2log {oof_metrics(t['pop'], pred, t)['oof_r2_log']:.3f}")

    print("\ngrid proizvodi, naselja sa procenom 0 (sva | pop > 0 | pop 100-500):")
    lo, hi = KLASA_VELICINE
    for ime, kolona, _ in GRID:
        nula = t[kolona] <= 0
        print(f"  {ime:16s} {int(nula.sum()):3d} | {int((nula & (t['pop'] > 0)).sum()):3d}"
              f" | {int((nula & t['pop'].between(lo, hi - 1)).sum()):3d}"
              f" | odnos zbira po opstini / popis: std "
              f"{(t.groupby('opstina_maticni_broj')[kolona].sum() / t.groupby('opstina_maticni_broj')['pop'].sum()).std():.3f}")

    print("\nspot provere (trenirani: prosek OOF preko semena, protokol opstina):")
    selo = t[(t.opstina_ime == SPOT_SELO[0]) & (t.naselje_ime == SPOT_SELO[1])]
    spot = t.index[t.naselje_maticni_broj.isin(SPOT)].tolist() + selo.index.tolist()
    kol = {"census_2022": t["pop"], "pop_2011": t.pop_2011, "WorldPop": oof[("worldpop_2022", "none")],
           "GHS_2022": oof[("ghs_2022_interp", "none")]}
    for ime in ("gbm_footprints", "gbm_footprints_addresses", "UB_gbm_footprints_dw_occupied"):
        kol[ime] = np.mean(oof[(ime, "opstina")], axis=0)
    sp = pd.DataFrame({k: np.asarray(v, dtype="float64")[spot] for k, v in kol.items()},
                      index=t.naselje_ime.iloc[spot].values)
    print(sp.round(0).to_string())


if __name__ == "__main__":
    main()
