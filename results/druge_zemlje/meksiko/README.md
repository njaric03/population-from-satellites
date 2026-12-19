# Meksiko, 4 savezne države: ponavljanje nalaza o depopulaciji (19.12.2026)

Zacatecas (32), Durango (10), Michoacán (16), Oaxaca (20).
Kod: `scripts/other_countries/mexico/` (iter.py, overture_fetch.py, features.py, analiza.py, dodatno.py).

## Izvori
- ITER 2020: `../iter_00_cpv2020_csv.zip` (www.inegi.org.mx/contenidos/programas/ccpv/2020/datosabiertos/iter/iter_00_cpv2020_csv.zip).
- ITER 2010: https://www.inegi.org.mx/contenidos/programas/ccpv/iter/zip/iter2010/iter_{01..32}txt10.zip (TSV, latin-1, koordinate dddmmss).
- ITER 2000: https://www.inegi.org.mx/contenidos/programas/ccpv/iter/zip/iter2000/iter_{01..32}txt00.zip.
  (Spisak: SCITEL www.inegi.org.mx/app/scitel/Default?ev=5 za 2010, ev=3 za 2000. Nepostojeći URL-ovi vraćaju 200 + HTML.)
- Marco Geoestadístico 2020: spisak fajlova iz https://www.inegi.org.mx/app/api/productos/interna_v2/ficha/datos?upc=889463807469&lang=false,
  fajlovi https://www.inegi.org.mx/contenidos/productos/prod_serv/contenidos/espanol/bvinegi/productos/geografia/marcogeo/889463807469/{NN}_{ime}.zip
  (npr. 32_zacatecas.zip). Sloj `{NN}l` = poligoni lokaliteta sa blokovima (urbani i ruralni "amanzanados"), `{NN}lpr` = tačke ruralnih lokaliteta.
  CRS MEXICO_ITRF_2008_LCC (metri).
- Overture Maps buildings, izdanje **2026-12-16.0**, HTTP range čitač (isti princip kao scripts/signals/undetected_buildings.py), 4 okvira po državama, 20,2 mil. zgrada u okvirima.

## Spajanje
Ključ ENTIDAD*10^7 + MUN*10^4 + LOC (LOC 1-9997). 2020: 189.432 lokaliteta; 2010: 192.247; 2000: 199.391.
2020 nađeno u 2010: 80,2% (100+ st.: 97,0%); i u 2000: 68,2% (100+ st.: 90,9%). Pomeraj koordinata 2010-2020: medijana 79 m, p90 351 m, >2 km 0,4%.

## Geometrija
Glavno: lokaliteti sa poligonom (sloj l), zgrada pripada lokalitetu po centroidu. U 4 države poligoni nose 92-96% stanovništva.
Sporedno: tačke (lpr) bez poligona, zgrade van svih poligona dodeljene najbližoj tački do 500 m; površina = konveksni omotač centroida + 50 m.

## Atributi
Isti 14 kao config.FP_ATRIBUTI i per_naselje.py (velika zgrada > 200 m², susedi u 50 m, nn_dist i n_50m nad svim zgradama okvira).

## Fajlovi
- `analiza_st4.log`: ceo ispis (metrike, korpe po trendu 2000-10 i 2010-20, OLS, bootstrap po klasama veličine, udeli praznih i sezonskih stanova po korpi), za poligone i za poligone + tačke.
- `dodatno_st4_polygon.log`: OLS sa odsečenom promenom i log rastom, tabela veličina x trend, najgora korpa po državi.
- `st4_{polygon,polygon_point}_metrics_per_seed.csv`, `_ratio_bins.csv`, `_ols.csv`, `_size_bootstrap.csv`, `_dwelling_shares.csv`.
- `st4_{...}_oof.parquet`: OOF prosek 5 semena po lokalitetu, za 3 modela x 2 podele.
- `iter_panel.parquet`: ITER 2020 spojen sa 2010 i 2000 (cela zemlja).

## Rezultat (poligoni, 9.187 lokaliteta, 780 opština; opština / država)
- Otisci: R²log 0,763 / 0,718, medAPE 31,5 / 34,7%. Plafon (+ log TVIVHAB, nastanjeni stanovi): 0,981 / 0,979.
- Odnos procena/popis po trendu 2000-10 (opština): 1,76 / 1,55 / 1,30 / 1,12 / 1,01 / 0,85; najgora korpa po državi 1,81 (n = 321). Plafon 1,06-1,09.
- Najgora korpa po državi zasebno: Durango 1,80, Michoacán 2,02, Oaxaca 1,41, Zacatecas 1,79.
- Veličina: jaz prazneća (<-30%) minus stabilna (>-10%) unutar klase pop 2010: <100 0,54 [0,32; 0,84], 100-250 0,43 [0,32; 0,57], 250-500 0,50 [0,38; 0,59], 500-1000 0,92 [0,53; 1,14].
- OLS log(odnos) sa log pop 2010, log zgrada, log površine, klaster opština. Glavna varijanta (bez praga): rang promene, -0,33 opština / -0,38 država, p < 1e-30. Sporedno: promena odsečena na [-0,6; 1] -0,54 -> -0,29; log rast -0,39 -> -0,19. Sirova promena daje ~0 zbog repa rasta (10x i više).
- Fond stanova iz popisa (VIVTOT, sa praznim) ne skida pristrasnost: 1,38.

## Ograde
- Popis 2020 rađen u pandemiji; ali efekat postoji i po prethodnom trendu 2000-10.
- Sezonski stanovi (VIVPAR_UT) rastu sa padom: medijana udela 0,11 u najgoroj korpi prema 0,06 u rastućim.
- Maskiranje ("*") u poligonskom skupu ~2% najgore korpe; u skupu sa tačkama 49%.
- Poligoni INEGI su tesni oko blokova, površina ne znači isto što i srpski atar.
- Sa 4 države podela po državi ima samo 4 folda.
