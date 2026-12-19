# Population of settlements from buildings and satellites

How many people live in a settlement, estimated only from what is visible from above, and
checked against the census in Serbia (4,720 settlements), Croatia and Mexico
(49,948 localities). Team: Nikola Jarić and Aleksandar Zdravković.

It started as a Deep Learning course project in September 2026
([docs/course-project.md](docs/course-project.md)). The question is now **where and why
estimates from buildings go wrong**.

```mermaid
flowchart TD
  A["<b>1 · Inputs</b><br/>census, settlement borders,<br/>buildings, satellite layers"]
  B["<b>2 · One row per settlement</b><br/>14 numbers about its buildings<br/>+ satellite signals"]
  C["<b>3 · Model predicts population</b><br/>never trained on the settlement's<br/>own municipality or district"]
  D["<b>4 · Compare with the census</b>"]
  A --> B --> C --> D
  D --> Q1["Emptying villages<br/>overestimated?"]
  D --> Q2["Large cities<br/>underestimated?"]
```

## Findings

1. **Buildings stay, people leave.** A model that sees only buildings overestimates
   settlements that are emptying, in all three countries, also after a control for size.
2. **Large cities fail**, because trees cannot predict above what they have seen, because
   the result depends on how the census cuts a city, and because tower blocks hold more
   people than their footprints suggest.
3. **Signals about the state of buildings fix most of 1.** TabPFN mostly helps with 2.

If an older census exists, buildings add almost nothing, so all of this matters where
there is no recent or reliable census.

## How it works

- **Unit and label**: a settlement and its latest census population, on a log scale.
  Older censuses are used only to group settlements by how they were already changing.
- **Features**: 14 numbers from Overture footprints per settlement (how much is built,
  building sizes and shapes, spacing). Serbia also has occupancy signals: GHSL built-up,
  Sentinel-2 NDVI of roofs and yards, night lights, AlphaEarth embeddings on building
  pixels.
- **Models**: gradient boosting as the reference, TabPFN as a foundation model.
- **Protocol**: 5-fold cross-validation grouped by municipality and, separately, by
  district (county, state), 5 seeds. Pairs like `30% / 32%` are always in that order.
- **Ratio**: predicted over census. 1.49 means 49% more people than the census found.
- **Worst bin**: settlements that lost over 40% between the two censuses before the target
  (2002 to 2011 in Serbia).

## Results

### 1. Buildings stay, people leave

![Ratio by population change](figures/depopulation_bias.png)

The further a Serbian settlement fell, the more it is overestimated (green). GHS-POP
(orange) does the same; WorldPop (blue) is flat only because it is fitted to the 2022
census.

| Boosting, footprints only | Serbia | Mexico | Croatia |
|---|---|---|---|
| medAPE | 30.0% / 32.2% | 30.7% / 32.1% | 29.5% / 31.9% |
| Ratio in the worst bin | 1.49 / 1.40 | 1.76 / 1.81 | 1.68 / 1.69 |
| Emptying minus stable, under 100 inhabitants | 0.40 (0.20 to 0.62) | 0.64 (0.52 to 0.77) | 0.46 (0.35 to 0.60) |

Most emptying settlements are tiny, so part of the effect is size, but it stays within
the same size class. Mexico is the strongest and not only tiny places: the gap is still
0.23 to 0.40 in the classes from 100 to 5,000 inhabitants, and 17 of the 20 states with
enough emptying localities show it (only localities with polygons; with the 189,000
point-only localities, mostly tiny, it does not survive the size control). In Croatia almost all emptying settlements are under
100 inhabitants. North Macedonia was tried and does
not count (55% error, effect gone after the size control).

### 2. What reduces it (Serbia, TabPFN, no census input)

| Inputs | medAPE | Ratio in the worst bin |
|---|---|---|
| Footprints | 26.1% / 29.0% | 1.41 / 1.34 |
| + centroid, elevation, NDVI, GHSL height | 19.3% / 23.3% | 1.16 / 1.15 |
| + GHSL observed 2018 + AlphaEarth on buildings | 16.6% / 18.9% | 1.08 / 1.08 |
| Upper bound: occupied dwellings from the census (boosting) | | 1.09 / 1.11 |

Any signal about the state of the building does most of the work; AlphaEarth mainly adds
accuracy. Details: [docs/signals-and-models.md](docs/signals-and-models.md).

In Mexico the signals do much less (boosting only). GHSL observed 2018 over the whole
country adds nothing (medAPE 30.7% to 30.6%, worst bin 1.75 to 1.76, the same as noise).
AlphaEarth in the four states tested first lowers the error (31.4% to 27.0% by
municipality) and the worst bin (1.76 to 1.52), but the centroid alone does the same
(27.5%, 1.52), and the mean over building pixels is no better than the mean over the whole
polygon. The polygons there are drawn tightly around the built-up area, so there is little
left for a building mask to add. Tables: `results/druge_zemlje/meksiko/cela_zemlja/signals_*.csv`.

### 3. Large cities

Predicted over census total for settlements above 50,000:

| | Serbia, 25 cities | Croatia, 7 cities |
|---|---|---|
| Boosting | 0.63 / 0.55 | 0.25 / 0.24 |
| Boosting + the other country's cities | 0.67 / 0.62 | 0.57 / 0.54 |
| TabPFN | 0.91 / 0.74 | 0.75 / 0.82 |
| TabPFN + the other country's cities | 0.87 / 0.77 | 0.95 / 0.96 |

How the census cuts a city decides the result for trees, much less for TabPFN:

| Same city, cut differently | Boosting | TabPFN | TabPFN + the other country's cities |
|---|---|---|---|
| Zagreb as one settlement (664,000) | 0.04 | 0.71 / 0.84 | 0.89 / 0.90 |
| Zagreb as 17 districts (767,131) | 0.44 / 0.52 | 0.57 / 0.62 | 0.77 / 0.77 |
| Belgrade as 10 census parts | 0.53 / 0.35 | 0.82 / 0.52 | |
| Belgrade merged into one row (1,197,714) | 0.05 | 0.72 / 0.60 | 0.89 / 0.83 |

- Trees cannot predict above the largest settlement they have seen, so one big row gets
  5% and the same city in pieces about 50%. TabPFN extrapolates, so splitting helps it
  little or even hurts.
- Splitting hurts TabPFN because tower-block districts are left on their own: Trešnjevka
  - jug gets 0.15 and Novi Zagreb - istok 0.23, in all 5 seeds above the 90th
  percentile of the interval. Footprints do not see that density.
- A merged city is one row, an illustration rather than a statistic, and its folds differ
  from the version in parts.

### 4. With an older census

On 4,599 Serbian settlements: copying the 2011 census misses by 26.9%, GHS-POP by 18.4%,
extending each settlement's own 2002-2011 trend by 10.7%, a model on the 2011 census and
trend by 8.4%, and adding buildings and GHSL brings it to 7.9%.

## Possible directions for a paper

- **A. Depopulation as an error mode of building-based estimates**: three countries, size
  control, upper bound, what fixes it. The closest work (Reiter, Jehling and Hecht, IJDE
  2026) only names depopulation as a limitation. Main candidate.
- **B. Cities and the census unit**: the same city gets 5% or 50% depending on how it is
  cut. A section of A or a short paper.
- **C. Refreshing an old census**: too thin alone, but it frames when A matters.

## Pending

Rerun and check:

- [ ] Rerun the Serbian base and the depopulation test, compare with [`results/`](results/) ([docs/running.md](docs/running.md)).
- [ ] Rerun Croatia and Mexico; some scripts in `scripts/other_countries/neighbours/` still read from `sus/raw/`.
- [ ] Which Overture release the original Serbian features came from (on the Databricks volume, `sources.update_time`).
- [ ] Make `scripts/tabfm/` run from the repository root.
- [ ] The notebooks still show the September output.

Open:

- [ ] TabPFN and the occupancy signals outside Serbia.
- [ ] Leave one country out: train on two, test on the third.
- [ ] Tower blocks: open building height products (3D-GloBFP, GlobalBuildingAtlas).
- [ ] A larger context for TabPFN than one 6 GB card allows.
- [ ] Anything that looks wrong or missing after the rerun.

## More

- [docs/running.md](docs/running.md): how to rerun everything, repository layout, data
  sources.
- [docs/signals-and-models.md](docs/signals-and-models.md): all signals, boosting against
  foundation models, the full census refresh table.
- [docs/course-project.md](docs/course-project.md): the September course version.
- [`results/`](results/): summary tables; each country folder has its own README.
