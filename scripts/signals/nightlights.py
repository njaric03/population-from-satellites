import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from scripts import config
from scripts.signals.common import KEY, download, load_settlements, zonal

# E2: night lights per settlement. Source: WorldPop Global_2000_2020 covariates for SRB
# (VIIRS annual composites 2012-2016 and DMSP 2000-2011, resampled to 3 arc-sec). The
# R2025A (2015-2030) covariate paths could not be found on the allowed host, so the
# latest VIIRS year available here is 2016, six years before the census.

BASE = "https://worldpop-public-data.soton.ac.uk/GIS/Covariates/Global_2000_2020/SRB"
VIIRS_YEARS = [2012, 2013, 2014, 2015, 2016]
DMSP_YEARS = [2000, 2005, 2011]
RAST_DIR = config.SIGNALS_RAST / "viirs"
LIT_THRESHOLD = 1.0           # nW/cm2/sr; background in rural Serbia is ~0.1 to 0.5
OUT_CSV = config.SIGNALS_OUT / "nightlight_features.csv"
RAW_CSV = config.SIGNALS_OUT / "nightlight_zonal_raw.csv"


def fetch_all() -> dict[str, Path]:
    tifs = {}
    for y in VIIRS_YEARS:
        name = f"srb_viirs_100m_{y}.tif"
        tifs[f"viirs_{y}"] = download(f"{BASE}/VIIRS/{name}", RAST_DIR / name)
    for y in DMSP_YEARS:
        name = f"srb_dmsp_100m_{y}.tif"
        tifs[f"dmsp_{y}"] = download(f"{BASE}/DMSP/{name}", RAST_DIR / name)
    for k, p in tifs.items():
        print(f"{k:11s} {p.stat().st_size / 1e6:5.1f} MB | {p.name}")
    return tifs


def derived_rasters(tifs: dict[str, Path]) -> dict[str, Path]:
    # mean VIIRS 2014-2016 (less noise than one year) and its lit mask (1/0).
    out = {"viirs_1416": RAST_DIR / "srb_viirs_mean_2014_2016.tif",
           "lit_1416": RAST_DIR / "srb_viirs_lit_2014_2016.tif"}
    if all(p.exists() for p in out.values()):
        return out
    arrs = []
    for y in (2014, 2015, 2016):
        with rasterio.open(tifs[f"viirs_{y}"]) as r:
            prof = r.profile
            arrs.append(r.read(1, masked=True))
    mean = np.ma.mean(np.ma.stack(arrs), axis=0)
    nod = -9999.0
    prof = prof | {"dtype": "float32", "nodata": nod, "compress": "deflate"}
    with rasterio.open(out["viirs_1416"], "w", **prof) as dst:
        dst.write(mean.filled(nod).astype("float32"), 1)
    lit = np.ma.where(mean > LIT_THRESHOLD, 1.0, 0.0)
    with rasterio.open(out["lit_1416"], "w", **prof) as dst:
        dst.write(np.ma.masked_array(lit, mean.mask).filled(nod).astype("float32"), 1)
    return out


def build_features(raw: pd.DataFrame, fp: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=raw.index)
    nb = fp.reindex(raw.index)["n_buildings"].astype("float64")
    roof = fp.reindex(raw.index)["roof_area_m2"].astype("float64")
    s = raw["viirs_1416_sum"]
    cells = raw["viirs_1416_count"]
    f["nl_log_sum_1416"] = np.log1p(s)
    f["nl_mean_1416"] = raw["viirs_1416_mean"]
    f["nl_lit_share_1416"] = raw["lit_1416_sum"] / cells.where(cells > 0)
    f["nl_per_building"] = s / nb.where(nb > 0)
    f["nl_per_roof_1000m2"] = 1000 * s / roof.where(roof > 0)
    f["nl_trend_viirs_1213_1516"] = np.log(
        (raw.viirs_2015_sum + raw.viirs_2016_sum + 1) / (raw.viirs_2012_sum + raw.viirs_2013_sum + 1))
    f["nl_trend_dmsp_2000_2011"] = np.log((raw.dmsp_2011_sum + 1) / (raw.dmsp_2000_sum + 1))
    f["nl_log_dmsp_2011"] = np.log1p(raw.dmsp_2011_sum)
    # settlements outside the WorldPop SRB mask: no valid cell, so missing, not zero
    f.loc[cells <= 0] = np.nan
    return f


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config.ensure_dirs(RAST_DIR, config.SIGNALS_OUT)
    tifs = fetch_all()
    tifs |= derived_rasters(tifs)
    naselja = load_settlements()
    if RAW_CSV.exists():
        raw = pd.read_csv(RAW_CSV).set_index(KEY)
    else:
        raw = pd.DataFrame(index=pd.Index(naselja[KEY].values, name=KEY))
        for k, p in tifs.items():
            z = zonal(p, naselja, ["sum", "count", "mean"])
            for op in ("sum", "count", "mean"):
                raw[f"{k}_{op}"] = z[op].reindex(raw.index).values
            print(f"zonal {k}: sum {raw[k + '_sum'].sum():,.1f} | settlements with 0 valid "
                  f"cells {int((raw[k + '_count'] <= 0).sum())}")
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
