import subprocess
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from exactextract import exact_extract

from scripts import config

# Shared helpers: download with curl (goes through the configured proxy), unzip one
# member, and area-weighted zonal stats per settlement like baselines.gridded.

KEY = "naselje_maticni_broj"


def download(url: str, dest: Path, timeout_s: int = 1800) -> Path:
    # Skip if already present; .part file so an interrupted download is not reused.
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "3", "--max-time", str(timeout_s),
                    "-o", str(part), url], check=True)
    part.rename(dest)
    return dest


def unzip_tif(zpath: Path, out_dir: Path) -> Path:
    # Extract the single .tif from a GHSL tile zip (members are flat file names).
    with zipfile.ZipFile(zpath) as z:
        tifs = [n for n in z.namelist() if n.lower().endswith(".tif")]
        if len(tifs) != 1:
            raise ValueError(f"{zpath.name}: expected one .tif, got {tifs}")
        name = Path(tifs[0]).name
        target = out_dir / name
        if not target.exists():
            with z.open(tifs[0]) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return target


def load_settlements() -> gpd.GeoDataFrame:
    return gpd.read_file(config.NASELJA_GPKG, layer="naselje", columns=[KEY])


def zonal(rast_path: Path, settlements: gpd.GeoDataFrame, ops: list[str]) -> pd.DataFrame:
    # exactextract 0.3.0: cell-coverage weighted ops, nodata skipped.
    import rasterio
    with rasterio.open(rast_path) as r:
        pol = settlements.to_crs(r.crs)
        return exact_extract(r, pol, ops, include_cols=[KEY], output="pandas").set_index(KEY)
