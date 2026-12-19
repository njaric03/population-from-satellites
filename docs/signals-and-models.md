# Occupancy signals and models in detail

The full tables behind the short version in the [main README](../README.md): which
census-free signals reduce the overestimate of shrinking settlements, how boosting and
tabular foundation models compare on them, and what buildings and satellites are worth
when an older census is available. Serbia only, all 4,720 settlements.

## Census-free signals with boosting

A follow-up to the course project, on all 4,720 settlements, with a gradient boosting
model on the 14 footprint features, GroupKFold by municipality and by district, 5 seeds.
The scripts are in `scripts/signals/`, `scripts/baselines/` and `scripts/analysis/`, and
the summary tables in [`results/depopulacija/`](../results/depopulacija/).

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

![Ratio by prior trend](../figures/occupancy_signals.png)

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

## Foundation models and AlphaEarth on building pixels

The same protocol without any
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

## Gridded population products

Gridded products were compared as baselines, not used as inputs. WorldPop Global2 R2025A
is fitted to the 2022 census in Serbia (R²log 0.999), so it is not an independent
baseline. GHS-POP R2023A rests on the 2011 census and overestimates the worst bin by 1.85.

## With a prior census

**Buildings add almost nothing.** On 4,599 settlements with a valid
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
