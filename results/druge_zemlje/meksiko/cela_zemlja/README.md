# Meksiko, cela zemlja (32 savezne države): ponavljanje nalaza o depopulaciji (19.12.2026)

Isti protokol i pravilo uspeha kao za 4 države (`../rezultati_4_drzave/README.md`, tamo su i URL-ovi ITER-a i
Marco Geoestadística). Kod: `scripts/other_countries/mexico/`.

## Podaci
- ITER 2000/2010/2020, ključ ENTIDAD+MUN+LOC (spoj: 80,2% lokaliteta 2020 u 2010, 97,0% za 100+ st.).
- Marco Geoestadístico 2020, svih 32 država; glavni skup = lokaliteti sa poligonom (sloj `l`).
- Overture buildings **2026-12-16.0**, cela zemlja: 68,0 mil. zgrada (centar bbox-a do 0,2° od nekog ITER lokaliteta;
  zgrada ide državi najbližeg lokaliteta, `overture_fetch.py` + `split_states.py`). Provera na Zacatecasu: broj zgrada
  u poligonima 1.155.537 prema 1.155.894 iz obrade po okviru države (razlika 0,03%).
- 14 atributa kao `scripts/footprint/per_naselje.py`; nn_dist i n_50m nad svim zgradama države.

## Protokol
HGB (isti CFG), cilj log1p(pop 2020), GroupKFold 5 foldova po opštini (2.469) i po državi (32), 5 semena.
Korpe promene (levo zatvorene, iste kao `GRANICE` u `scripts/analysis/depopulation_bias.py`):
**< -40% | -40..-30% | -30..-20% | -20..-10% | -10..0% | >= 0%**, promena = pop_kasnije / pop_ranije - 1.
Glavne korpe su po prethodnom trendu 2000-2010. Kontrola veličine: OLS log(odnos) na rang promene (percentil) sa
log pop 2010, log broja zgrada, log površine, klaster po opštini; jaz prazneća (< -30%) minus stabilna (> -10%) unutar
klasa pop 2010, bootstrap 2000.

## Rezultat (poligoni, 49.948 lokaliteta)
| | opština | država |
|---|---|---|
| R²log otisci | 0,785 | 0,773 |
| medAPE otisci | 30,7% | 32,1% |
| plafon + nastanjeni stanovi (TVIVHAB), R²log | 0,979 | 0,979 |
| najgora korpa (2000-10 < -40%, n = 1.310) | 1,75 | 1,80 |
| najgora korpa po 2010-20 (n = 1.280) | 2,16 | 2,19 |
| rang OLS bez / sa kontrolama veličine | -0,58 / -0,34 | -0,62 / -0,37 |

Odnos po korpama 2000-10 (opština): 1,75 / 1,52 / 1,31 / 1,17 / 1,04 / 0,88. Plafon sa TVIVHAB 1,04-1,09 svuda.
Fond stanova iz popisa (VIVTOT, sa praznim) ne skida pristrasnost: 1,34.

Jaz unutar klasa veličine (opština): <100 0,64 [0,52; 0,77]; 100-250 0,40 [0,36; 0,45]; 250-500 0,28 [0,17; 0,36];
500-1000 0,23 [0,13; 0,44]; 1000-5000 0,24 [0,14; 0,48]; >5000 n = 7.
Sporedno: odsečena promena [-0,6; 1] -0,28 / -0,30 sa kontrolama, log rast -0,16 / -0,17.

Po državama (`mx_polygon_worst_by_state.csv`): od 20 država sa bar 20 lokaliteta u najgoroj korpi, 17 ima >= 1,15.
Izuzeci: Chiapas 0,79, Estado de México 0,79 (i stabilna je tamo 0,69), Veracruz 1,07. Razlog nije proveren.

Gradovi (opština): 5-50 hilj. st. zbir procena/popis 0,93; 50-300 hilj. 1,23; preko 300 hilj. 0,46 (veliki gradovi
potcenjeni, kao u Srbiji).

**Pravilo uspeha (najgora korpa >= 1,15 i preživi kontrolu veličine): prođeno na celoj zemlji.**

## Signali nastanjenosti
GHSL observed 2018, 10 m (BUILT-S BUFRAC i NRES, 7 pločica), cela zemlja, 6 kolona kao `ghsl_observed.py`
(bez MSZ i visina): medAPE 30,7 -> 30,6 / 32,1 -> 32,1, najgora korpa 1,75 -> 1,76; šum 6 kolona isto.
**GHSL ovde ne dodaje ništa** (u Srbiji 1,49 -> 1,25). Izvlačenje provereno: ćelije pokrivaju poligon (1,01),
GHSL površina 1,8x krovova, korelacija sa log pop 0,75. Verovatno zato što su INEGI poligoni tesni oko izgrađenog
pa GHSL ponavlja otiske.

AlphaEarth 2022 (Source Coop tge-labs/aef v1, overview 20 m, 97 pločica), SAMO 4 prvobitne države (9.187 lokaliteta),
srednja vrednost nad pikselima sa centrom zgrade (kao m22B) i nad celim poligonom; geo = lon, lat, nadmorska visina
iz ITER-a. medAPE opština / država (država = 4 folda):
| | opština | država | najgora korpa |
|---|---|---|---|
| otisci | 31,4 | 34,7 | 1,76 / 1,83 |
| + geo | 27,5 | 36,1 | 1,52 / 1,83 |
| + AEF poligon | 27,2 | 33,1 | 1,53 / 1,67 |
| + AEF zgrade | 27,0 | 33,5 | 1,52 / 1,57 |
| + geo + AEF poligon | 26,6 | 32,4 | 1,50 / 1,83 |
| + geo + AEF zgrade | 26,5 | 33,8 | 1,51 / 1,78 |
| + šum 64 | 31,9 | 35,4 | 1,81 / 1,80 |

Pravilo 1 poen na oba protokola: AEF zgrade prema otiscima prolazi (-4,4 / -1,2), povrh geo prolazi (-1,1 / -2,3),
ali prema proseku celog poligona NE (-0,2 / +0,4, a uz geo -0,2 / +1,4). U Meksiku je poligon već skoro samo
izgrađeni deo, pa razlika zgrade/poligon iz Srbije ne može da se vidi. Jaz u klasi <100 sa AEF zgradama 0,45
(otisci 0,57), rang OLS -0,33 -> -0,24: AEF smanjuje pristrasnost, ne uklanja je.

## Ograde
- Popis 2020 u pandemiji; efekat postoji i po trendu 2000-10.
- Sezonski stanovi (VIVPAR_UT) rastu sa padom: medijana 0,11 u najgoroj korpi, 0,05 u rastućim.
- Skup poligoni + tačke (189.432 lokaliteta, većina ispod 20 st., najgora korpa dobrim delom maskirana):
  najgora korpa 1,21, ali rang OLS sa kontrolama -0,02 (ns), tj. kod sitnih tačkastih lokaliteta veličina objašnjava sve.
- Poligoni INEGI su tesni oko blokova, površina ne znači isto što i srpski atar.
- Promene granica i spajanje lokaliteta između popisa nisu modelovani (mogući uzrok kod Chiapasa i Estado de México).

## Fajlovi
- `analiza_mx.log`, `dodatno_mx_polygon.log`: ceo ispis glavne analize i dodatnih provera.
- `mx_polygon_*.csv` (glavno), `mx_polygon_point_*.csv` (sporedno): metrike po semenu, korpe, OLS, bootstrap,
  udeli stanova, najgora korpa po državi.
- `signals_ghsl_*`, `signals_aef_*`: per_seed, summary, size_control (+ log).
- `ghsl_obs_raw.csv`: GHSL sume po lokalitetu.
- Parquet (nije za repo): `mx_polygon_oof.parquet` (OOF prosek 5 semena), `aef_features_4drzave.parquet`.
