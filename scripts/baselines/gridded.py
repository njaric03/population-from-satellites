import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from exactextract import exact_extract
from rasterio import features, windows
from shapely.geometry import box

from scripts import config

# Gotovi grid proizvodi populacije svedeni na naselje: baseline bez ikakvog treninga
# na popisu. Zbir po poligonu je ponderisan udelom celije u poligonu (exactextract):
# medijana naselja je oko 1000 celija od 100 m, ali najmanja imaju par desetina, pa
# celije na granici nisu zanemarljive; zbir po centru celije (all_touched=False) se
# racuna uporedo, kao provera.

PROIZVODI = {
    "wp_2022": config.WORLDPOP_TIF,
    "ghs_2020": config.GHS_POP_2020,
    "ghs_2025": config.GHS_POP_2025,
}
GODINA_CILJ = 2022           # popis; GHS ima epohe 2020 i 2025, izmedju se interpolira
RAP_KIM = 9                  # rap_sifra okruga na Kosovu i Metohiji
ZVANICNI_ZBIR = 6_647_003    # Popis 2022, 4721 naselje bez KiM


def load_settlements() -> gpd.GeoDataFrame:
    # Poligoni naselja; samo kljuc i geometrija.
    return gpd.read_file(config.NASELJA_GPKG, columns=["naselje_maticni_broj"])


def check_coverage(naselja: gpd.GeoDataFrame, rast) -> None:
    # Naselja koja izlaze iz okvira rastera bi tiho dobila manji zbir. WorldPop fajl je
    # isecen po svojoj granici drzave, pa par granicnih naselja malo viri; to se
    # ispisuje, a prekida se tek ako je odsecen ozbiljan deo povrsine.
    b = rast.bounds
    g = naselja.bounds
    viri = (g.minx < b.left) | (g.maxx > b.right) | (g.miny < b.bottom) | (g.maxy > b.top)
    geo = naselja.geometry.make_valid()       # par RPJ poligona nije validno za GEOS
    van = pd.Series(0.0, index=naselja.index)
    with warnings.catch_warnings():
        # odnos povrsina u stepenima je dovoljno tacan za ovu proveru
        warnings.simplefilter("ignore", UserWarning)
        van[viri] = geo[viri].difference(box(*b)).area / geo[viri].area
    for i in np.flatnonzero(van > 0):
        print(f"  naselje {naselja.naselje_maticni_broj.iloc[i]}: {van.iloc[i]:.1%} "
              f"povrsine van okvira rastera")
    if (van > 0.5).any():
        raise ValueError(f"{int((van > 0.5).sum())} naselja vecinom van rastera")


def area_weighted_sums(rast, poligoni: gpd.GeoDataFrame, kljuc: str) -> pd.DataFrame:
    # exactextract: sum je ponderisan udelom celije u poligonu, count je zbir udela
    # validnih celija. nodata celije se preskacu, pa je za GHS count povrsina naselja u
    # celijama, a za WorldPop (constrained, nenaseljeno je nodata) broj naseljenih celija.
    return exact_extract(rast, poligoni, ["sum", "count"], include_cols=[kljuc],
                         output="pandas").set_index(kljuc)


def cell_centre_sums(rast, poligoni: gpd.GeoDataFrame) -> np.ndarray:
    # Zbir celija ciji centar pada u poligon (rasterize, all_touched=False); provera.
    prozor = windows.from_bounds(*poligoni.total_bounds, transform=rast.transform)
    prozor = prozor.round_offsets().round_lengths()
    prozor = prozor.intersection(windows.Window(0, 0, rast.width, rast.height))
    podaci = rast.read(1, window=prozor, masked=True).filled(0).astype("float64")
    podaci[~np.isfinite(podaci) | (podaci < 0)] = 0
    oznake = features.rasterize(
        ((g, i + 1) for i, g in enumerate(poligoni.geometry)),
        out_shape=podaci.shape, transform=rast.window_transform(prozor),
        fill=0, all_touched=False, dtype="int32")
    return np.bincount(oznake.ravel(), weights=podaci.ravel(),
                       minlength=len(poligoni) + 1)[1:]


def raster_total(rast) -> float:
    # Zbir svih validnih celija fajla (za WorldPop: cela Srbija koju fajl pokriva).
    ukupno = 0.0
    for _, prozor in rast.block_windows(1):
        blok = rast.read(1, window=prozor, masked=True).filled(0).astype("float64")
        ukupno += float(blok[np.isfinite(blok) & (blok > 0)].sum())
    return ukupno


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    naselja = load_settlements()
    okruzi = gpd.read_file(config.OKRUZI_GPKG, columns=["okrug_sifra", "rap_sifra"])
    okruzi["kim"] = okruzi.rap_sifra == RAP_KIM
    print("naselja:", len(naselja), "| crs:", naselja.crs.to_epsg())

    out = pd.DataFrame({"naselje_maticni_broj": naselja.naselje_maticni_broj.values})
    for ime, putanja in PROIZVODI.items():
        with rasterio.open(putanja) as rast:
            print(f"\n[{ime}] {putanja.name} | crs {rast.crs} | celija {rast.res} "
                  f"| nodata {rast.nodata}")
            pol = naselja.to_crs(rast.crs)
            check_coverage(pol, rast)
            zbir = area_weighted_sums(rast, pol, "naselje_maticni_broj")
            out[ime] = zbir["sum"].reindex(out.naselje_maticni_broj).values
            out[f"{ime}_celija"] = zbir["count"].reindex(out.naselje_maticni_broj).values
            out[f"{ime}_centar"] = cell_centre_sums(rast, pol)

            po_okrugu = area_weighted_sums(rast, okruzi.to_crs(rast.crs), "okrug_sifra")
            po_okrugu = okruzi.set_index("okrug_sifra").join(po_okrugu)
            srbija = float(po_okrugu.loc[~po_okrugu.kim, "sum"].sum())
            kim = float(po_okrugu.loc[po_okrugu.kim, "sum"].sum())
            u_naseljima = float(out[ime].sum())
            print(f"  u naseljima (ponderisano): {u_naseljima:,.0f} "
                  f"| po centru celije: {out[f'{ime}_centar'].sum():,.0f}")
            print(f"  okruzi bez KiM: {srbija:,.0f} | van poligona naselja a u Srbiji: "
                  f"{srbija - u_naseljima:,.0f} | okruzi KiM: {kim:,.0f}")
            if ime.startswith("wp"):
                ukupno = raster_total(rast)
                print(f"  ceo fajl: {ukupno:,.0f} | van svih naselja: "
                      f"{ukupno - u_naseljima:,.0f} ({(ukupno - u_naseljima) / ukupno:.1%})")

    # linearna interpolacija po naselju izmedju epoha 2020 i 2025
    w = (GODINA_CILJ - 2020) / (2025 - 2020)
    out["ghs_2022_interp"] = (1 - w) * out.ghs_2020 + w * out.ghs_2025
    out["ghs_2022_interp_centar"] = (1 - w) * out.ghs_2020_centar + w * out.ghs_2025_centar

    print(f"\nzbir po proizvodu (popis 2022 = {ZVANICNI_ZBIR:,}):")
    for ime in ["wp_2022", "ghs_2020", "ghs_2025", "ghs_2022_interp"]:
        print(f"  {ime:16s} ponderisano {out[ime].sum():>12,.0f} ({out[ime].sum() / ZVANICNI_ZBIR:.3f})"
              f" | centar {out[f'{ime}_centar'].sum():>12,.0f}"
              f" | naselja sa 0: ponderisano {(out[ime] <= 0).mean():.2%},"
              f" centar {(out[f'{ime}_centar'] <= 0).mean():.2%}")
    print(f"  medijana povrsine naselja u GHS celijama od 100 m: {out.ghs_2020_celija.median():.0f}"
          f" | min {out.ghs_2020_celija.min():.1f}"
          f" | ispod 100 celija: {(out.ghs_2020_celija < 100).sum()} naselja")
    print(f"  medijana naseljenih (validnih) WorldPop celija po naselju: "
          f"{out.wp_2022_celija.median():.0f} | naselja bez ijedne: {(out.wp_2022_celija == 0).sum()}")

    config.ensure_dirs(config.NASELJE_GRIDDED.parent)
    out.round(2).to_csv(config.NASELJE_GRIDDED, index=False)
    print("WROTE", config.NASELJE_GRIDDED, "| rows:", len(out))


if __name__ == "__main__":
    main()
