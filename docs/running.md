# Data, running and repository layout

How to rerun everything, what is where, and where the data comes from. Back to the
[main README](../README.md).

## Running

Python 3.11 or newer. `pip install -r requirements.txt`. Everything runs from the
repository root; scripts inside the package run with `-m`. `data/` is not in git. The intermediate tables
behind every number in the README (features per settlement, AlphaEarth means,
out-of-fold predictions, the Croatian and Mexican panels) are shared privately by Nikola
as one zip, because the licences of the Serbian census and GeoSrbija data are unclear.
Raw inputs are downloaded from the sources below. All paths are in
[`scripts/config.py`](../scripts/config.py).

Serbian base, in this order, since each step reads the output of the one before:

```
python -m scripts.preprocessing.build_labels        # census .xlsx + RPJ geometry -> naselje_pop_final.csv
python -m scripts.preprocessing.build_census_extra  # censuses 1948-2011, dwellings -> naselje_popis_extra.csv
python -m scripts.preprocessing.make_dataset_table  # centroid, district, area -> naselje_table.parquet
python -m scripts.footprint.per_naselje             # Overture footprints -> 14 features per settlement
python -m scripts.baselines.gridded                 # WorldPop and GHS-POP per settlement
python -m scripts.analysis.depopulation_bias        # Result 1 for Serbia
```

Occupancy signals and Q3, each one module, for example
`python -m scripts.signals.ghsl_observed` or `python -m scripts.signals.census_update`.
Rasters are read from `data/rasteri/` and outputs go to `data/signals/`; both can be
redirected with the `POPULACIJA_SIGNALS_*` variables.

Other countries: `scripts/other_countries/mexico/` (iter, overture_fetch, features,
analiza, dodatno) and `scripts/other_countries/neighbours/` (census, polygons, features,
analysis per country, then `faza3_*` for the cities). These are research scripts run as
plain files with arguments; the README next to each result folder says what was run and
what came out.

Foundation models: `scripts/tabfm/`, see Pending in the main README.

Some names are in Serbian: *naselje* is a settlement, *opština* a municipality, *okrug* a
district, *popis* the census, *zgrade* buildings, *druge zemlje* other countries.

## Repository layout

| Path | What |
|---|---|
| `scripts/preprocessing`, `scripts/footprint` | labels and footprint features |
| `scripts/signals`, `scripts/baselines`, `scripts/analysis` | occupancy signals, gridded baselines, depopulation test, Q3 |
| `scripts/other_countries` | Mexico, Croatia, North Macedonia, the city experiments |
| `scripts/tabfm` | foundation model runs (TabPFN, TabICL, Kumo, AlphaEarth extraction) |
| `scripts/sentinel`, `core`, `notebooks` | the course project (tiles, deep models, Databricks) |
| `results/` | summary tables, each folder with its own README where needed |
| `docs/` | the course project and the detailed signal and model comparisons |

## Data sources

| Role | Source |
|---|---|
| Imagery | Sentinel-2 L2A, Copernicus Data Space / openEO (https://dataspace.copernicus.eu) |
| Settlement geometry | Register of Spatial Units, GeoSrbija (https://download.geosrbija.rs) |
| Population (label) | 2022 Census, Statistical Office of the Republic of Serbia (https://popis2022.stat.gov.rs/sr-latn/popisni-podaci-eksel-tabele/) |
| Building footprints | Overture Maps (https://docs.overturemaps.org/guides/buildings/) |
| Built-up surface, volume, height | GHSL R2023A, JRC (https://human-settlement.emergence.jrc.ec.europa.eu) |
| Night lights | VIIRS and DMSP covariates, WorldPop (https://www.worldpop.org); annual VNL V2.1 and V2.2, Earth Observation Group (https://eogdata.mines.edu) |
| Satellite embeddings | AlphaEarth Foundations annual embeddings 2018 and 2022, Source Cooperative `tge-labs/aef` (CC BY 4.0) |
| Earlier censuses, dwellings | Statistical Office of the Republic of Serbia, comparative tables 1948-2022 |
| Gridded baselines | GHS-POP R2023A, WorldPop Global2 R2025A |
| Mexico | INEGI, ITER 2000, 2010, 2020 and Marco Geoestadístico 2020 (https://www.inegi.org.mx) |
| Croatia | DZS censuses 2001, 2011, 2021 by settlement (https://dzs.gov.hr); Zagreb city districts, data.zagreb.hr |
| North Macedonia | State Statistical Office, censuses 2002 and 2021 (https://www.stat.gov.mk) |

Starting reference: Yeh et al., *Using publicly available satellite imagery and deep
learning to understand economic well-being in Africa*, Nature Communications (2020).
