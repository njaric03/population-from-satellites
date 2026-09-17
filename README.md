# Population estimation from satellite imagery

A project for the Deep Learning course at the Department of Mathematics and Informatics,
Faculty of Sciences, University of Novi Sad. Deep models estimate the population of
settlements in Serbia (excluding Kosovo and Metohija) from publicly available remote
sensing data, and the estimates are compared with the official 2022 census. Team: Nikola
Jarić and Aleksandar Zdravković.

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

Joining the census with the settlement geometry matches **99.98%** of 4,721 settlements in
168 municipalities, and the total agrees with the official census population of
**6,646,833**.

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

## Data sources

| Role | Source |
|---|---|
| Imagery (input) | Sentinel-2 L2A, Copernicus Data Space / openEO (https://dataspace.copernicus.eu) |
| Settlement geometry | Register of Spatial Units, GeoSrbija (https://download.geosrbija.rs) |
| Population (label) | 2022 Census, Statistical Office of the Republic of Serbia (https://popis2022.stat.gov.rs/sr-latn/popisni-podaci-eksel-tabele/) |
| Building footprints | Overture Maps (https://docs.overturemaps.org/guides/buildings/) |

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
