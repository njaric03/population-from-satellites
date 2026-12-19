# Population estimation from satellite imagery

A project for the Deep Learning course at the Department of Mathematics and Informatics,
Faculty of Sciences, University of Novi Sad. Deep models estimate the population of
settlements in Serbia (excluding Kosovo and Metohija) from publicly available remote
sensing data, and the estimates are compared with the official 2022 census. Team: Nikola
Jarić and Aleksandar Zdravković.

**After the course project.** The course version (September 2026) is everything up to and
including [Results](#results) and is unchanged. Nikola later continued with one question:
where and why does the footprint model go wrong. What was added:

- a fix in the labels (the settlement Gradska in Crna Trava was skipped, the census total
  is 6,647,003) and tables from the earlier censuses, 1948 to 2011;
- a comparison with WorldPop and GHS-POP per settlement;
- the main finding, [the model overestimates settlements that are emptying](#depopulation-bias-and-what-a-prior-census-is-worth),
  with what GHSL, night lights, NDVI per building and AlphaEarth embeddings do about it;
- what buildings and satellites are worth when an old census is available (almost nothing);
- tuned boosting models and seven tabular foundation models on the same protocol;
- [the same test in Mexico and Croatia, and why large cities fail](#other-countries-and-large-cities);
- [what is left to do](#future-work).

```mermaid
flowchart LR
  S["Sentinel-2 L2A<br/>openEO"] --> P1["1 · 2.24 km tiles<br/>ResNet-18, loss on the sum"]
  O["Overture<br/>building footprints"] --> P2["2 · 14 features<br/>MLP · GBM · TabFM"]
  O --> P2b["2b · 2-channel raster<br/>ResNet-18"]
  S --> F2["F2 · multimodal<br/>2 backbones + MLP branch"]
  O --> F2
  P1 --> F1["F1 · stacking<br/>Ridge in log space"]
  P2 --> F1
  F2 --> F1
  P2b -. "dropped: R²log 0.67" .-> F1
  C["2022 census<br/>SORS"] --> L(["label: log1p(pop)"])
```

## Approaches

Two complementary base approaches and two ways of fusing them:

| # | Notebook | Input | Idea |
|---|---|---|---|
| 1 | `02_tiles_train.ipynb` | Sentinel-2 tiles, 2.24 km | population per tile (softplus), a settlement is the sum of its tiles, loss on the sum; settlements range from villages to cities, so a fixed crop per settlement does not work (MAUP) |
| 2 | `03_footprint_train.ipynb` | 14 structured building-footprint features per settlement, all derived from geometry (amount, shape, layout) | MLP on `log1p(pop)`; gradient boosting as the baseline |
| 2b | `03_footprint_train.ipynb` | the same footprints, rasterised into 2 channels (coverage, building density) | ResNet-18 regression on `log1p(pop)`: does the spatial layout carry anything beyond the counts? |
| 2c | `03_footprint_train.ipynb` | the same features, the same folds | TabFM (tabular foundation model, Google, June 2026): no training per fold, the whole fold goes into the context and prediction takes one pass |
| F1 | `05_fusion_train.ipynb` | OOF predictions of approaches 1, 2 and F2 (2b is dropped, see Results) | stacking (Ridge in log space) plus post-hoc calibration per approach; no GPU needed |
| F2 | `04_multimodal_train.ipynb` | Sentinel crop + footprint raster + the 14 structured features of the same settlement | two ResNet-18 backbones (512-d each) and an MLP branch (32-d), concatenated into a shared head, trained end to end |

All approaches share one evaluation protocol (`core`): a 5-fold GroupKFold split by
municipality (no spatial leakage between training and validation), an out-of-fold (OOF)
prediction for every settlement exactly once, the same set of metrics and the same summary
plot, so the results are directly comparable across approaches.

The population distribution is extremely skewed (median settlement ~265, Belgrade ~1.4M),
so mean absolute errors and linear R² on totals would measure only the largest cities. The
main metrics are therefore R² in log1p space, the median absolute percentage error
(medAPE), the population-weighted relative error (wMAPE) and the bias as a ratio of totals.
The municipality-level aggregate is also computed without the two largest municipalities,
because that separates "the model does not work" from "megacities do not extrapolate under
GroupKFold". Everything is computed by `core.cv.oof_metrics`.

## Results

The numbers, each tagged with its source notebook, are in
[`results/metrike_po_pristupu.csv`](results/metrike_po_pristupu.csv), which
`scripts.report` builds from the executed notebooks without access to the Databricks
account. The plots are in [`figures/`](figures/).

### The labels were checked before modelling

Joining the census with the settlement geometry matches **all** 4,721 settlements in
168 municipalities, and the total agrees with the official census population of
**6,647,003**.

The completeness of the Overture fields was measured, not assumed: **the number of floors
is present for 0.76% of buildings and the height for 0.05%**, unevenly across districts.
An estimate of built volume (floors × footprint) was therefore dropped, and every feature
is derived from 2D geometry.

### Comparison of approaches on 910 common settlements

This intersection is used because that many settlements have **both** a satellite crop and
footprints; the tabular model was trained on all 4,720, where it reaches R²log 0.875.

| Approach | R²log | medAPE | wMAPE |
|---|---|---|---|
| Satellite tiles (1) | `0.810` ▇▇▇▇▇▇···· | 0.41 | 0.78 |
| Footprints, tabular (2) | `0.905` ▇▇▇▇▇▇▇▇▇· | 0.25 | 0.42 |
| Multimodal (F2) | `0.880` ▇▇▇▇▇▇▇▇·· | 0.35 | 0.57 |
| **Fusion, stacking (F1)** | `0.925` ▇▇▇▇▇▇▇▇▇· | 0.24 | 0.39 |

**Stacking is the best of all.** The meta-model gives the most weight to footprints
(coefficient 0.59), with 0.26 each for tiles and the multimodal model. The joint
multimodal model (0.880) **did not beat its best single input** (0.905), which is a finding
rather than a training bug. At the municipality level R²log is 0.815, or 0.861 without the
two largest cities, and the error grows with settlement size: medAPE is 0.16 for
settlements of 500 to 5,000 inhabitants and rises to 0.47 above 50,000.

### The raster carries nothing beyond the counts

On 912 common settlements, from the submitted run: tabular model `0.906`, GBM `0.903`,
**raster (ResNet on 2 channels) `0.669`**. The spatial layout of buildings adds no
information beyond the plain counts, so 2b is left out of the fusion.

> Not in `metrike_po_pristupu.csv`: the cell that computes these was extended for
> approach 2c, so they wait for notebook 03 to run to the end again.

### TabFM against the MLP and GBM, all 4,720 settlements

Same folds, same features, only the model differs:

| Model | R²log | medAPE | wMAPE | bias | municipality R²log |
|---|---|---|---|---|---|
| MLP | `0.875` | 0.29 | **0.34** | 0.86 | 0.84 |
| GBM | `0.862` | 0.29 | **0.35** | 0.87 | 0.86 |
| **TabFM** | `0.877` | 0.26 | **0.21** | 0.94 | 0.92 |

R²log barely changes. **The difference is in the aggregate metrics**: wMAPE falls from 0.34
to 0.21, the bias rises from 0.86 to 0.94, and the municipality R²log goes from 0.84 to
0.92. With the MLP and GBM the error on large settlements accumulates in the total, while
TabFM handles them better, which matters more for estimating totals than R² itself. On the
raw features, without `log1p`, TabFM gives the same R²log: it does on its own the
preprocessing the other models need.

Post-hoc calibration changes almost nothing, because the slopes on the log-log scale are
already close to 1 (1.00 to 1.08), so it stays as a check rather than a correction.

## Depopulation bias and what a prior census is worth

A follow-up to the course project, on all 4,720 settlements, with a gradient boosting
model on the 14 footprint features, GroupKFold by municipality and by district, 5 seeds.
The scripts are in `scripts/signals/`, `scripts/baselines/` and `scripts/analysis/`, and
the summary tables in [`results/depopulacija/`](results/depopulacija/).

**Buildings stay, people leave.** A model that only sees buildings overestimates
settlements that were already shrinking: in settlements that lost more than 40% of their
population between 2002 and 2011, the median ratio of predicted to census population in
2022 is **1.49** (by municipality) and 1.40 (by district). The prior trend is used for the
bins because the change up to 2022 is mechanically tied to the target.

| Inputs, no census | R²log municipality / district | Ratio in the worst bin |
|---|---|---|
| Footprints | 0.848 / 0.786 | 1.49 / 1.40 |
| + night lights (VIIRS 2012-16, DMSP) | 0.865 / 0.807 | 1.40 / 1.40 |
| + Sentinel-2 NDVI per building, 2022 and change from 2018 | 0.876 / 0.823 | 1.36 / 1.31 |
| + GHSL built-up, 100 m epochs | 0.894 / 0.871 | 1.28 / 1.25 |
| + GHSL built-up observed 2018, 10 m | 0.900 / 0.877 | 1.25 / 1.16 |
| GHSL observed 2018 alone, no footprints | 0.887 / 0.874 | |
| Upper bound: occupied dwellings from the census | 0.976 / 0.974 | 1.09 / 1.11 |

![Ratio by prior trend](figures/occupancy_signals.png)

Three caveats that were measured rather than assumed:

- **Part of the bias is size.** 415 of the 473 settlements in the worst bin had fewer than
  100 inhabitants in 2011. With controls for size the coefficient on the prior trend falls
  from -0.91 to -0.27 (by municipality, p = 0.007) and is not significant by district.
  Within the class under 100 inhabitants, shrinking settlements are still overestimated by
  0.40 more than stable ones (95% interval 0.20 to 0.62).
- **It is not one model's quirk.** Ridge gives 2.05 in the worst bin, random forest 1.58,
  boosting 1.47 to 1.50. Tuned CatBoost, XGBoost and LightGBM (nested, 30 Optuna trials)
  reach R²log 0.853 to 0.857 by municipality and leave the bias unchanged.
- **"Satellites do not see abandoned houses as built" is not supported.** The share of
  Overture buildings that Sentinel-derived built-up layers miss does not explain the
  residual once size is fixed (5.1 million buildings checked).

**Foundation models and AlphaEarth on building pixels.** The same protocol without any
census input, with tabular foundation models run on a single RTX 2060 (TabPFN 3.5, Kumo,
TabICL; 5 seeds) and the 2022 AlphaEarth annual embedding (64 dimensions, 10 m) averaged
only over pixels that contain an Overture building. "Physics" is eight hand-made columns:
centroid, terrain elevation, Sentinel-2 NDVI of roofs and yards, and GHSL building height.
TabPFN, median absolute percentage error by municipality / district:

| Inputs, no census | medAPE | Ratio in the worst bin |
|---|---|---|
| Footprints (boosting, for reference) | 30.0% / 32.2% | 1.49 / 1.40 |
| Footprints | 26.1% / 29.0% | 1.41 / 1.34 |
| Footprints + centroid | 22.1% / 27.5% | 1.23 / 1.31 |
| Footprints + centroid + 64 columns of noise | 22.1% / 27.1% | 1.23 / 1.27 |
| Footprints + AlphaEarth, mean over the whole polygon | 21.2% / 25.2% | 1.27 / 1.32 |
| Footprints + AlphaEarth, mean over building pixels | 17.7% / 20.6% | 1.12 / 1.09 |
| Footprints + physics | 19.3% / 23.3% | 1.16 / 1.15 |
| Footprints + physics + AlphaEarth on buildings | 17.1% / 19.5% | 1.10 / 1.05 |
| Footprints + GHSL observed 2018 + physics | 18.5% / 21.3% | 1.16 / 1.14 |
| Footprints + GHSL observed 2018 + physics + AlphaEarth on buildings | 16.6% / 18.9% | 1.08 / 1.08 |

Kumo agrees within 0.3 points on every row. What the table does and does not say:

- **Where the embedding is read matters more than the embedding.** The polygon mean is
  mostly geography; the mean over building pixels is worth 3.5 to 4.6 points more.
- **Hand-made physics gets most of the way.** With boosting, footprints plus the eight
  physics columns match footprints plus AlphaEarth (22.7% / 25.6% against 23.3% / 25.6%),
  and AlphaEarth on top of GHSL and physics adds about 1 point. With foundation models it
  still adds 1.7 to 4.5 points, in every seed.
- **The overestimate of shrinking settlements falls from about 40% to about 10% and most
  of that survives the size control.** Within the class under 100 inhabitants the gap
  between shrinking and stable settlements goes from 0.42 (0.22 to 0.62) to 0.13 (0.01 to
  0.26) by municipality, and from 0.31 to 0.06 by district. AlphaEarth on top of physics
  does not narrow it further (0.22 against 0.19): any signal about the state of the
  building and its surroundings does the job, the embedding mainly buys accuracy.
- **The change of the embedding from 2018 to 2022 carries nothing** (-0.15 / +0.02 points),
  and with the 2011 census as input all of these signals are worth 0.1 to 0.5 points.
- **Annual night lights from EOG** (VNL 2014, 2021, 2022) are worth 1 to 1.5 points on
  top of footprints and nothing on top of GHSL observed.

The foundation model runs were made outside this package (scripts in `scripts/tabfm/`);
the tables are in `fm_*.csv`, `gbm_alphaearth_zgrade.csv` and `nocna_svetla_eog.csv`.

Gridded products were compared as baselines, not used as inputs. WorldPop Global2 R2025A
is fitted to the 2022 census in Serbia (R²log 0.999), so it is not an independent
baseline. GHS-POP R2023A rests on the 2011 census and overestimates the worst bin by 1.85.

**With a prior census, buildings add almost nothing.** On 4,599 settlements with a valid
2011 count (municipalities that boycotted the 2011 census are left out), median absolute
percentage error for 2022:

| Method | medAPE |
|---|---|
| Copy of the 2011 census | 26.9% |
| GHS-POP 2022 (interpolated) | 18.4% |
| Own 2002-2011 trend extrapolated, no learning | 10.7% |
| Model trained on 1991-2002-2011, no 2022 labels | 9.1% |
| GBM on 2011 population and trend | 8.4% |
| + footprints and address counts | 8.1% |
| + GHSL observed 2018 | 7.9% |

Labelling more municipalities barely helps: 2% of them already give about 10%, and 80%
give 8%. The overestimate of shrinking settlements stays at 1.23 to 1.28 even with the
census, and the error is concentrated in the smallest settlements (25% under 100
inhabitants, 3.4% above 5,000).

## Other countries and large cities

The footprint model and protocol were repeated outside Serbia with the same 14 features
(Overture release 2026-12-16.0), boosting on log population, grouped folds at two levels
and 5 seeds. Scripts are in `scripts/other_countries/`, tables in
[`results/druge_zemlje/`](results/druge_zemlje/).

| | Serbia | Mexico, 4 states | Croatia |
|---|---|---|---|
| Units | 4,720 settlements | 9,187 localities with polygons | 6,728 settlements |
| Census, prior censuses | 2022; 2011, 2002 | 2020; 2010, 2000 | 2021; 2011, 2001 |
| medAPE, footprints only | 30.0% / 32.2% | 31.5% / 34.7% | 29.5% / 31.9% |
| Ratio in the worst bin of the prior trend | 1.49 / 1.40 | 1.76 / 1.81 | 1.68 / 1.69 |
| Gap shrinking minus stable, under 100 inhabitants | 0.40 (0.20 to 0.62) | 0.54 (0.32 to 0.84) | 0.46 (0.35 to 0.60) |
| Coefficient on the rank of the prior trend, size controls | | -0.33 / -0.38 | -0.11 / -0.13 |

The overestimate of shrinking settlements repeats in both. In Mexico (Zacatecas, Durango,
Michoacán, Oaxaca; INEGI ITER and Marco Geoestadístico) it is stronger and is not confined
to tiny places: the median locality in the worst bin has 312 inhabitants and the gap holds
up to the class of 500 to 1,000. In Croatia (DZS) it is weaker once size is controlled,
because almost all shrinking settlements are under 100 inhabitants, and it does not change
without the counties hit by the 2020 earthquakes. North Macedonia was tried and is not
counted as a confirmation: 194 settlements have no Overture building, the error is 55%,
and the effect does not survive the size control (p = 0.20).

**Large cities fail for two separate reasons.** Sum of predicted over census population
for settlements above 50,000, by municipality / by district or county:

| Training rows | Serbia, 25 cities | Croatia, 7 cities |
|---|---|---|
| Boosting, own country | 0.63 / 0.55 | 0.25 / 0.24 |
| Boosting, + cities of the other country | 0.67 / 0.62 | 0.57 / 0.54 |
| Boosting, control: + the same number of villages | 0.51 / 0.45 | 0.19 / 0.20 |
| TabPFN, own country | 0.91 / 0.74 | 0.75 / 0.82 |
| TabPFN, + cities of the other country | 0.87 / 0.77 | 0.95 / 0.96 |
| TabPFN, control: + villages | 0.88 / 0.72 | 0.79 / 0.86 |

- **Extrapolation.** Trees cannot predict above the largest value they have seen: Zagreb,
  one settlement of 664,000, gets 0.04 from boosting and 0.70 to 0.84 from TabPFN. Cities
  from the neighbouring country help Croatia a lot and Serbia not reliably (the rule set
  in advance, 5 points on both protocols, was not met for Serbia with either model).
- **How the census unit is cut.** With boosting, Zagreb as 17 city districts gets 0.44 to
  0.52 instead of 0.13, and Belgrade merged from its 10 census parts into one row of 1.2
  million gets 0.05 instead of 0.35 to 0.53. The same city, the same buildings.
- **Density that footprints do not see.** Districts of tower blocks stay at about 0.3 to
  0.4 whatever is added: Novi Beograd, Novi Zagreb - istok, Trešnjevka - jug.
- **Uncertainty.** The 10% to 90% interval of TabPFN covers about 90% of Serbian cities
  when folds are by municipality and 62% to 72% when they are by district, that is, when
  Belgrade is entirely out of the context.

The foundation model scripts are in `scripts/tabfm/`. They were run on a local GPU from
their own folder, next to copies of the reference table and protocol, so they are kept as
a record of what was run rather than as part of the package.

Rasters are read from `data/rasteri/` and outputs go to `data/signals/`; both can be
redirected with the `POPULACIJA_SIGNALS_*` variables in
[`scripts/config.py`](scripts/config.py). Each script is run as a module, for example
`python -m scripts.signals.census_update`.

## Future work

- **Mexico is only half done.** Four states out of 32 and only the depopulation test with
  footprints. The whole country, the occupancy signals (GHSL observed, AlphaEarth on
  building pixels) and the city test were not run there.
- **More neighbours.** Romania (villages are points, polygons only for communes), Hungary
  (no earlier census per settlement found) and Bulgaria (the statistical office blocks
  automated requests) were looked at and left out. Croatia has no dwellings by occupancy
  per settlement, so there is no upper bound there.
- **Leave one country out.** Train on two countries and test on the third, instead of only
  adding rows from a neighbour.
- **Tower blocks.** Footprints carry no height and nothing tried so far fixes Novi Beograd
  or Novi Zagreb. Open building-height products (3D-GloBFP, GlobalBuildingAtlas) were not
  tested.
- **Units of similar size.** The Zagreb and Belgrade experiment suggests comparing and
  training on units of similar size, for example city districts everywhere. Split, Rijeka
  and Osijek were not split.
- **Larger context for foundation models.** Everything ran on one 6 GB card, which caps
  the context at about 11,000 rows; the joint table of three countries does not fit.
- **Foundation models outside Serbia.** In Mexico and Croatia the depopulation test was
  run with boosting only.
- The notebooks still show the output of the September run.

## Data sources

| Role | Source |
|---|---|
| Imagery (input) | Sentinel-2 L2A, Copernicus Data Space / openEO (https://dataspace.copernicus.eu) |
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

## Running

The scripts form a package, so they run from the repository root with `-m`. The order is
not arbitrary, since each step reads the output of an earlier one:

```
pip install -r requirements.txt
python -m scripts.preprocessing.build_labels        # census .xlsx + geometry -> naselje_pop_final.csv
python -m scripts.preprocessing.make_dataset_table  # master table (centroid, district, area) -> naselje_table.parquet
python -m scripts.footprint.per_naselje             # Overture footprints -> 14 features per settlement (approach 2)
python -m scripts.sentinel.cutouts subset           # openEO: composite per district -> 1 crop per settlement
python -m scripts.footprint.rasters                 # footprints -> 2-channel rasters (approach 2b)
python -m scripts.sentinel.tiles                    # composites -> 2.24 km tiles (approach 1)
```

`footprint.per_naselje` and `sentinel.cutouts` can run in parallel, while
`footprint.rasters` and `sentinel.tiles` need both. Two more scripts sit outside the
pipeline: `scripts.footprint.coverage` checks Overture footprint coverage on a sample of
villages, because sparse footprints would make the signal unreliable exactly where the
population is smallest, and `scripts.report` extracts the plots and the metrics table from
the executed notebooks.

Training ran on **Databricks**: the finished `data/` is uploaded to a UC Volume, then a
notebook is opened and run with `Run all`. The catalog, schema and MLflow experiment
depend on the workspace, so they are set through `POPULACIJA_VOLUME` and
`POPULACIJA_MLFLOW_EXPERIMENT`, and all paths are in
[`scripts/config.py`](scripts/config.py). For the fusion the training notebooks run first,
each saving `oof_<approach>.parquet`, and then `05_fusion_train`, which picks up every OOF
parquet it finds. GBM and TabFM stay out of the fusion, because on the same features the
inputs of the meta-model would be almost collinear.

Locally, without `/databricks` on disk, `core.environment` falls back to `out/` and
`mlruns/`. Training on the full dataset makes no sense without a GPU, so locally only
`01_eda` and `05_fusion_train` are run. TabFM downloads its weights from Hugging Face
(`google/tabfm-1.0.0-pytorch`) without an account or token, under the
`tabfm-non-commercial-v1.0` licence, and requires Python >= 3.11. `data/`, `out/`,
`mlruns/`, the weights and the OOF parquet files are not in git; they are regenerated by
running and kept with the MLflow run as artifacts.

Some file and column names are in Serbian: *naselje* is a settlement, *opština* a
municipality, *okrug* a district, *pristup* an approach and *popis* the census.
