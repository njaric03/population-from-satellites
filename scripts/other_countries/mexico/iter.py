import glob, sys
import numpy as np, pandas as pd

R = "data/mexico/raw"
COLS = ["ENTIDAD","MUN","LOC","NOM_LOC","LONGITUD","LATITUD","ALTITUD","POBTOT"]

def read2020():
    d = pd.read_csv(f"{R}/iter2020/iter_00_cpv2020/conjunto_de_datos/conjunto_de_datos_iter_00CSV20.csv",
                    dtype=str, encoding="utf-8")
    return d

def readtxt(pat):
    parts = []
    for f in sorted(glob.glob(pat)):
        parts.append(pd.read_csv(f, sep="\t", dtype=str, encoding="latin-1"))
    return pd.concat(parts, ignore_index=True)

def dms(s):
    # 2020: 102°17'45.768" W ; 2010/2000: 1021745 (dddmmss)
    s = str(s).strip()
    if "°" in s:
        import re
        m = re.match(r"(\d+)°(\d+)'([\d.]+)\"\s*([NSEW])", s)
        if not m: return np.nan
        v = int(m[1]) + int(m[2])/60 + float(m[3])/3600
        return -v if m[4] in "WS" else v
    if not s.isdigit(): return np.nan
    s = s.zfill(6)
    sec, mn, dg = int(s[-2:]), int(s[-4:-2]), int(s[:-4])
    return dg + mn/60 + sec/3600

def clean(d, year):
    d = d.copy()
    for c in ("ENTIDAD","MUN","LOC"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d.LOC > 0) & (d.LOC < 9998) & (d.MUN > 0)].copy()
    d["lon"] = -d.LONGITUD.map(dms).abs()
    d["lat"] = d.LATITUD.map(dms)
    d["pop"] = pd.to_numeric(d.POBTOT, errors="coerce")
    d["key"] = d.ENTIDAD*10**7 + d.MUN*10**4 + d.LOC
    print(year, "localities", len(d), "pop", int(d["pop"].sum()), "dup keys", d.key.duplicated().sum(),
          "missing coords", d.lat.isna().sum())
    return d

if __name__ == "__main__":
    d20 = clean(read2020(), 2020)
    d10 = clean(readtxt(f"{R}/iter2010/*.txt"), 2010)
    d00 = clean(readtxt(f"{R}/iter2000/*.txt"), 2000)
    keep20 = ["key","ENTIDAD","MUN","LOC","NOM_LOC","lon","lat","ALTITUD","pop","VIVTOT","TVIVHAB","TVIVPAR",
              "VIVPAR_HAB","VIVPAR_DES","VIVPAR_UT","TVIVPARHAB"]
    keep20 = [c for c in keep20 if c in d20.columns]
    t = d20[keep20].rename(columns={"pop":"pop_2020"})
    for c in ["VIVTOT","TVIVHAB","TVIVPAR","VIVPAR_HAB","VIVPAR_DES","VIVPAR_UT","TVIVPARHAB"]:
        if c in t: t[c] = pd.to_numeric(t[c], errors="coerce")  # "*" -> NaN
    t = t.merge(d10[["key","pop","lon","lat"]].rename(columns={"pop":"pop_2010","lon":"lon10","lat":"lat10"}), on="key", how="left")
    t = t.merge(d00[["key","pop"]].rename(columns={"pop":"pop_2000"}), on="key", how="left")
    print("2020 matched to 2010:", t.pop_2010.notna().mean().round(4), " to 2000:", t.pop_2000.notna().mean().round(4))
    for th in (0, 50, 100):
        m = t.pop_2020 >= th
        print(f" pop2020>={th}: n={m.sum()} m2010={t.pop_2010[m].notna().mean():.4f} both={(t.pop_2010[m].notna()&t.pop_2000[m].notna()).mean():.4f}")
    print("2010 localities found in 2020:", d10.key.isin(t.key).mean().round(4), "pop share", d10[d10.key.isin(t.key)]["pop"].sum()/d10["pop"].sum())
    # coordinate drift for matched
    from math import radians
    m = t.lat10.notna()
    dd = np.hypot((t.lon[m]-t.lon10[m])*np.cos(np.radians(t.lat[m]))*111.32, (t.lat[m]-t.lat10[m])*110.57)
    print("coord drift km median", dd.median().round(3), "p90", dd.quantile(.9).round(3), ">2km share", (dd>2).mean().round(4))
    t["drift_km"] = np.nan; t.loc[m, "drift_km"] = dd
    t.to_parquet("data/mexico/out/iter_panel.parquet", index=False)
    print(t.columns.tolist())
