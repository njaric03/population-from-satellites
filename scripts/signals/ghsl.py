import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from scripts import config
from scripts.signals.common import KEY, download, load_settlements, unzip_tif, zonal

# E1: GHSL R2023A built-up layers (Sentinel-2 / Landsat derived, no population input)
# summed per settlement. Tile R4_C20 (Mollweide, 100 m) covers all of Serbia; checked
# against the settlement bounds in main().

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
TILE = "R4_C20"
RAST_DIR = config.SIGNALS_RAST / "ghsl"

# (column, product folder, layer name)
LAYERS = [
    ("s_1975", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E1975_GLOBE_R2023A_54009_100"),
    ("s_1990", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E1990_GLOBE_R2023A_54009_100"),
    ("s_2000", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2000_GLOBE_R2023A_54009_100"),
    ("s_2010", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2010_GLOBE_R2023A_54009_100"),
    ("s_2020", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100"),
    ("s_nres_2000", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E2000_GLOBE_R2023A_54009_100"),
    ("s_nres_2020", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E2020_GLOBE_R2023A_54009_100"),
    ("v_2000", "GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2000_GLOBE_R2023A_54009_100"),
    ("v_2020", "GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100"),
    ("v_nres_2020", "GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_NRES_E2020_GLOBE_R2023A_54009_100"),
    ("h_agbh_2018", "GHS_BUILT_H_GLOBE_R2023A", "GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100"),
    ("h_anbh_2018", "GHS_BUILT_H_GLOBE_R2023A", "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100"),
]

OUT_CSV = config.SIGNALS_OUT / "ghsl_features.csv"
RAW_CSV = config.SIGNALS_OUT / "ghsl_zonal_raw.csv"
EPS = 1.0   # m2 / m3, keeps ratios finite in settlements with ~no built-up


def url(product: str, layer: str) -> str:
    return f"{BASE}/{product}/{layer}/V1-0/tiles/{layer}_V1_0_{TILE}.zip"


def fetch_all() -> dict[str, Path]:
    tifs = {}
    for col, product, layer in LAYERS:
        z = download(url(product, layer), RAST_DIR / f"{layer}_V1_0_{TILE}.zip")
        tifs[col] = unzip_tif(z, RAST_DIR)
        with rasterio.open(tifs[col]) as r:
            print(f"{col:12s} {z.stat().st_size / 1e6:6.1f} MB zip | {r.dtypes[0]} "
                  f"nodata {r.nodata} | {r.crs} | {r.bounds}")
    return tifs


def weighted_height_raster(h_path: Path, s_path: Path, out: Path) -> Path:
    # h * s per cell, so sum(h*s)/sum(s) is built-surface weighted height per settlement.
    if out.exists():
        return out
    with rasterio.open(h_path) as h, rasterio.open(s_path) as s:
        if h.transform != s.transform or h.shape != s.shape:
            raise ValueError("H and S grids differ")
        hv = h.read(1, masked=True).filled(0).astype("float32")
        sv = s.read(1, masked=True).filled(0).astype("float32")
        prof = h.profile | {"dtype": "float32", "nodata": None, "compress": "deflate"}
        with rasterio.open(out, "w", **prof) as dst:
            dst.write(hv * sv, 1)
    return out


def build_features(raw: pd.DataFrame, fp: pd.DataFrame) -> pd.DataFrame:
    # Per-settlement features from the zonal sums; fp has raw (not log) roof_area_m2.
    f = pd.DataFrame(index=raw.index)
    s20, s00, s90, s75, s10 = (raw[f"s_{y}"] for y in (2020, 2000, 1990, 1975, 2010))
    f["ghs_log_s_2020"] = np.log1p(s20)
    f["ghs_log_v_2020"] = np.log1p(raw.v_2020)
    f["ghs_res_share_s_2020"] = (1 - raw.s_nres_2020 / (s20 + EPS)).clip(0, 1)
    f["ghs_res_share_v_2020"] = (1 - raw.v_nres_2020 / (raw.v_2020 + EPS)).clip(0, 1)
    f["ghs_log_v_res_2020"] = np.log1p((raw.v_2020 - raw.v_nres_2020).clip(lower=0))
    f["ghs_height_vs"] = raw.v_2020 / (s20 + EPS)                    # m, volume / surface
    f["ghs_height_anbh"] = raw.hs_anbh_2018 / (raw.s_2020_for_h + EPS)
    f["ghs_height_agbh"] = raw.hs_agbh_2018 / (raw.s_2020_for_h + EPS)
    roof = fp.reindex(raw.index)["roof_area_m2"].astype("float64")
    f["ghs_s_per_roof"] = s20 / (roof + EPS)
    f["ghs_v_per_roof"] = raw.v_2020 / (roof + EPS)
    f["ghs_growth_2000_2020"] = np.log((s20 + EPS) / (s00 + EPS))
    f["ghs_growth_1990_2000"] = np.log((s00 + EPS) / (s90 + EPS))
    f["ghs_growth_1975_1990"] = np.log((s90 + EPS) / (s75 + EPS))
    f["ghs_new_share_2010_2020"] = ((s20 - s10) / (s20 + EPS)).clip(-1, 1)
    f["ghs_old_share_1975"] = (s75 / (s20 + EPS)).clip(0, 2)
    f["ghs_res_growth_2000_2020"] = np.log(
        ((s20 - raw.s_nres_2020).clip(lower=0) + EPS) / ((s00 - raw.s_nres_2000).clip(lower=0) + EPS))
    return f


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config.ensure_dirs(RAST_DIR, config.SIGNALS_OUT)
    tifs = fetch_all()
    naselja = load_settlements()

    with rasterio.open(tifs["s_2020"]) as r:
        b = r.bounds
        tb = naselja.to_crs(r.crs).total_bounds
    inside = tb[0] >= b.left and tb[2] <= b.right and tb[1] >= b.bottom and tb[3] <= b.top
    print(f"settlement bounds {np.round(tb)} inside tile {TILE}: {inside}")
    if not inside:
        raise ValueError("tile does not cover all settlements, neighbours needed")

    if RAW_CSV.exists():
        raw = pd.read_csv(RAW_CSV).set_index(KEY)
    else:
        raw = pd.DataFrame(index=naselja[KEY].values)
        raw.index.name = KEY
        for col, _, _ in LAYERS:
            z = zonal(tifs[col], naselja, ["sum", "count"])
            raw[col] = z["sum"].reindex(raw.index).values
            print(f"zonal {col}: total {raw[col].sum():,.0f} | NaN {int(raw[col].isna().sum())}")
        for h in ("agbh", "anbh"):
            hs = weighted_height_raster(tifs[f"h_{h}_2018"], tifs["s_2020"],
                                        RAST_DIR / f"hs_{h}_2018_x_s_2020_{TILE}.tif")
            raw[f"hs_{h}_2018"] = zonal(hs, naselja, ["sum"])["sum"].reindex(raw.index).values
        raw["s_2020_for_h"] = raw["s_2020"]
        raw.to_csv(RAW_CSV)
        print("WROTE", RAW_CSV)

    fp = pd.read_parquet(config.NASELJE_FOOTPRINTS).set_index(KEY)
    feats = build_features(raw, fp)
    feats.reset_index().to_csv(OUT_CSV, index=False, float_format="%.6g")
    print("WROTE", OUT_CSV, "| rows", len(feats), "| non-missing all features:",
          int(feats.notna().all(axis=1).sum()))
    print(feats.describe().T.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
