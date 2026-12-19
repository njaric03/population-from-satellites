"""EOG VIIRS annual median-masked lights: cut Serbia, then coverage-weighted values per settlement.

    python viirs_eog.py cut 2014      # windowed read straight from the .gz
    python viirs_eog.py zonal
The pixel is 15 arc seconds (about 460 m), so exactextract weights each pixel by covered share:
sum = sum(radiance * share), mean = sum / sum(share). 2014 and 2021 are V2.1, 2022 is V2.2.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

DATA = Path(__file__).resolve().parent.parent
TIF = DATA / "rasteri" / "viirs_eog"
BOX = (18.5, 41.5, 23.5, 46.5)


def cut(year):
    src = next((Path.home() / "Downloads").glob(f"VNL_*_{year}_global_*.median_masked.dat.tif.gz"))
    TIF.mkdir(parents=True, exist_ok=True)
    with rasterio.open(f"/vsigzip/{src.as_posix()}") as r:
        w = from_bounds(*BOX, r.transform).round_offsets().round_lengths()
        a = np.concatenate([r.read(1, window=Window(w.col_off, w.row_off + i, w.width, min(64, w.height - i)))
                            for i in range(0, w.height, 64)])
        p = {"driver": "GTiff", "count": 1, "dtype": a.dtype, "crs": r.crs, "transform": r.window_transform(w),
             "width": w.width, "height": w.height, "compress": "lzw", "nodata": r.nodata}
        print(year, src.name, "global", r.width, r.height, r.crs, "res", r.res, "nodata", r.nodata)
    with rasterio.open(TIF / f"vnl_{year}_srb.tif", "w", **p) as d:
        d.write(a, 1)
    print(year, "cut", a.shape, "bounds", tuple(round(x, 4) for x in rasterio.open(TIF / f"vnl_{year}_srb.tif").bounds),
          "min", a.min(), "max", a.max(), "zero share", round(float((a == 0).mean()), 3), "not finite", int((~np.isfinite(a)).sum()))


def zonal():
    from exactextract import exact_extract
    s = gpd.read_file(DATA / "naselja" / "naselje.gpkg", columns=["naselje_maticni_broj"])
    s["geometry"] = s.geometry.make_valid()
    o = pd.DataFrame({"maticni_broj": s.naselje_maticni_broj})
    for y in (2014, 2021, 2022):
        with rasterio.open(TIF / f"vnl_{y}_srb.tif") as r:
            e = exact_extract(r, s.to_crs(r.crs), ["sum", "mean"], include_cols=["naselje_maticni_broj"], output="pandas")
        e = e.set_index("naselje_maticni_broj").reindex(o.maticni_broj)
        o[f"sum_{y}"], o[f"mean_{y}"] = e["sum"].to_numpy(), e["mean"].to_numpy()
    f = DATA / "tabfm" / "out" / "viirs_eog_po_naselju.csv"
    o.round(3).to_csv(f, index=False)
    print("rows", len(o), "unique ids", o.maticni_broj.nunique(), "missing", int(o.isna().sum().sum()), "bytes", f.stat().st_size)
    print(o.drop(columns="maticni_broj").describe().round(3).to_string())
    print("no light:", {y: int((o[f"sum_{y}"] == 0).sum()) for y in (2014, 2021, 2022)})
    print(o.filter(like="sum").corr("spearman").round(3).to_string())


cut(sys.argv[2]) if sys.argv[1] == "cut" else zonal()
