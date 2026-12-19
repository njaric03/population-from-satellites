import sys

import numpy as np
import openpyxl
import pandas as pd

from scripts import config
from scripts.preprocessing.build_labels import n_plain, n_strip, walk_naselja

GODINE = [1948, 1953, 1961, 1971, 1981, 1991, 2002, 2011, 2022]

# Popis 2011 je u ove dve opstine bojkotovan; RZS daje samo zbir opstine, a za
# naselja "...", pa brojevi za 2011 (i promene preko 2011) nisu uporedivi.
BOJKOT_2011 = {"ПРЕШЕВО", "БУЈАНОВАЦ"}

# t1i, kolone D..I: ukupno, nastanjeni, privremeno nenastanjeni, napusteni,
# za odmor i rekreaciju, samo za delatnost
STANOVI = ["dw_total", "dw_occupied", "dw_temp_unoccupied", "dw_abandoned",
           "dw_recreation", "dw_business"]

KLJUC = ["k_op", "k_na"]


def rzs_num(v) -> float:
    # Celija RZS tabele -> broj; "-" je 0, "..." i prazna celija znace da podatka nema.
    s = "" if v is None else str(v).strip()
    if s == "-":
        return 0.0
    if s in ("", "...", "…"):
        return np.nan
    return float(s)


def read_sheet(putanja):
    return openpyxl.load_workbook(putanja, data_only=True).worksheets[0]


def with_keys(df: pd.DataFrame) -> pd.DataFrame:
    # Isti kljucevi kao u build_labels, da bi se kasnije spojilo preko maticnog broja.
    df["k_op"] = df.opstina.map(n_strip)
    df["k_na"] = df.naselje.map(n_plain)
    return df


def load_comparative() -> pd.DataFrame:
    # Uporedni pregled 1948-2022: kolona B je tip naselja ("г" = gradsko), C..K godine.
    ws = read_sheet(config.RZS_UPOREDNI)
    if [ws.cell(8, c).value for c in range(3, 12)] != GODINE:
        raise ValueError("uporedni pregled: godine nisu u kolonama C..K")
    rows = [[op, na, str(ws.cell(r, 2).value or "").strip() == "г"]
            + [rzs_num(ws.cell(r, c).value) for c in range(3, 12)]
            for r, op, na in walk_naselja(ws)]
    return with_keys(pd.DataFrame(
        rows, columns=["opstina", "naselje", "urban"] + [f"pop_{g}" for g in GODINE]))


def load_dwellings() -> pd.DataFrame:
    # Stanovi (t1i): dva reda po jedinici, "број" pa "m2"; povrsina se uzima za ukupno
    # i nastanjene.
    ws = read_sheet(config.RZS_STANOVI)
    rows = []
    for r, op, na in walk_naselja(ws):
        if ws.cell(r, 3).value != "број" or ws.cell(r + 1, 3).value != "m2":
            raise ValueError(f"t1i red {r}: ocekivan par redova број/m2")
        rows.append([op, na] + [rzs_num(ws.cell(r, c).value) for c in range(4, 10)]
                    + [rzs_num(ws.cell(r + 1, c).value) for c in (4, 5)])
    return with_keys(pd.DataFrame(
        rows, columns=["opstina", "naselje"] + STANOVI + ["floor_m2_total", "floor_m2_occupied"]))


def load_age() -> pd.DataFrame:
    # Starost i pol: tri reda po jedinici (С/М/Ж), uzima se С. Kolona D je ukupno,
    # E..V su petogodisnje grupe (R..V = 65-69 do 85+), X je prosecna starost. Naselja
    # bez stanovnika imaju praznu celiju za ukupno, pa se ukupno tada sabira iz grupa.
    ws = read_sheet(config.RZS_STAROST)
    if not str(ws.cell(3, 18).value).startswith("65") or \
            not str(ws.cell(2, 24).value).startswith("Просечна"):
        raise ValueError("starost: kolone 65+ ili prosecne starosti nisu na ocekivanom mestu")
    rows = []
    for r, op, na in walk_naselja(ws):
        if ws.cell(r, 3).value != "С":
            raise ValueError(f"starost red {r}: ocekivan red С (ukupno)")
        grupe = [rzs_num(ws.cell(r, c).value) for c in range(5, 23)]
        ukupno = rzs_num(ws.cell(r, 4).value)
        rows.append([op, na, sum(grupe) if np.isnan(ukupno) else ukupno,
                     sum(grupe[13:]), rzs_num(ws.cell(r, 24).value)])
    return with_keys(pd.DataFrame(
        rows, columns=["opstina", "naselje", "pop_age_table", "n_65plus", "mean_age"]))


def ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    # a / b, NaN gde je imenilac 0 ili nema podatka
    return (a / b.where(b > 0)).round(4)


def build_table(upor: pd.DataFrame = None, stan: pd.DataFrame = None,
                star: pd.DataFrame = None) -> tuple[pd.DataFrame, pd.Series]:
    # Spoj tri tabele po (k_op, k_na) + izvedene kolone; vraca i masku redova kojima
    # fali bar jedna od tri tabele.
    upor = load_comparative() if upor is None else upor
    stan = load_dwellings() if stan is None else stan
    star = load_age() if star is None else star

    # outer spoj sortira po kljucu, pa se redosled iz RZS tabele vraca preko _red
    t = upor.assign(_red=range(len(upor)))
    t = t.merge(stan.drop(columns=["opstina", "naselje"]), on=KLJUC, how="outer",
                validate="one_to_one", indicator="_stan")
    t = t.merge(star.drop(columns=["opstina", "naselje"]), on=KLJUC, how="outer",
                validate="one_to_one", indicator="_star")
    t = t.sort_values("_red", na_position="last").reset_index(drop=True)
    nespojeni = (t._stan != "both") | (t._star != "both")

    t["boycott_2011"] = t.k_op.isin(BOJKOT_2011)
    t["share_65plus"] = ratio(t.n_65plus, t.pop_age_table)
    # bez stanovnika RZS za prosecnu starost daje "-", sto nije starost 0
    t["mean_age"] = t.mean_age.where(t.pop_age_table > 0)
    t["change_2011_2022"] = ratio(t.pop_2022 - t.pop_2011, t.pop_2011)
    t["change_2002_2011"] = ratio(t.pop_2011 - t.pop_2002, t.pop_2002)
    t["dwellings_per_capita"] = ratio(t.dw_total, t.pop_2022)
    # nenastanjeni = svi osim nastanjenih (privremeno, napusteni, odmor, delatnost)
    t["share_unoccupied"] = ratio(t.dw_total - t.dw_occupied, t.dw_total)

    brojevi = [f"pop_{g}" for g in GODINE] + STANOVI + ["floor_m2_total", "floor_m2_occupied"]
    t[brojevi] = t[brojevi].round().astype("Int64")
    kolone = ["opstina", "naselje", "k_op", "k_na", "urban", "boycott_2011"] + brojevi + [
        "mean_age", "share_65plus", "change_2011_2022", "change_2002_2011",
        "dwellings_per_capita", "share_unoccupied"]
    return t[kolone], nespojeni


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    upor, stan, star = load_comparative(), load_dwellings(), load_age()
    print("naselja - uporedni:", len(upor), "| stanovi:", len(stan), "| starost:", len(star))
    print("duplikati (opstina, naselje) - uporedni:", int(upor.duplicated(KLJUC).sum()),
          "| stanovi:", int(stan.duplicated(KLJUC).sum()),
          "| starost:", int(star.duplicated(KLJUC).sum()))

    t, nespojeni = build_table(upor, stan, star)
    print(f"spojeno u sve tri tabele: {int((~nespojeni).sum())}/{len(t)}")
    if nespojeni.any():
        print("nespojeno:", int(nespojeni.sum()))
        print(t.loc[nespojeni, ["opstina", "naselje"]].to_string(index=False))

    po_starosti = upor[KLJUC + ["pop_2022"]].merge(star[KLJUC + ["pop_age_table"]], on=KLJUC)
    print("pop 2022 zbir - uporedni:", int(upor.pop_2022.sum()),
          "| starost:", int(star.pop_age_table.sum()),
          "| naselja gde se razlikuju:",
          int((po_starosti.pop_2022 != po_starosti.pop_age_table).sum()))
    print("stanovi ukupno:", int(stan.dw_total.sum()),
          "| nastanjeni:", int(stan.dw_occupied.sum()))
    print("bojkot 2011:", int(t.boycott_2011.sum()), "naselja",
          "| pop_2011 bez podatka:", int(t.pop_2011.isna().sum()))

    t.to_csv(config.NASELJE_POPIS_EXTRA, index=False, encoding="utf-8-sig")
    print("WROTE", config.NASELJE_POPIS_EXTRA.name, "| rows:", len(t),
          "| urban:", int(t.urban.sum()))


if __name__ == "__main__":
    main()
