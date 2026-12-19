# Hrvatska, faza 2 (19.12.2026. kasno uveče)
Isti protokol kao Srbija/Meksiko: Overture 2026-12-16 zgrade (8,43 mil. u okviru, 2,88 mil. u naseljima), 14 atributa,
HGB na log1p, GroupKFold po opštini (554) i po županiji (21), 5 semena. Labela popis 2021, korpe po trendu 2001-2011.
Poligoni: Overture/OSM locality, 6.728 naselja 1:1 = 99,5% stanovništva 2021 (zgrada ide najmanjem poligonu koji je sadrži, jer OSM ima ugnježdene lokalitete).
Kod: scripts/other_countries/neighbours/hr_poligoni2.py, hr_features.py, hr_analiza.py. Logovi: hr_analiza.log (sve), hr_bez_potresa.log (bez Grada Zagreba, Zagrebačke, Krapinsko-zagorske, Sisačko-moslavačke).
Plafona nema: nastanjeni stanovi po naselju ne postoje (samo po opštini).

## Metrike (opština / županija)
R²log 0,873 / 0,855, medAPE 29,5 / 31,9%, zbir procena/popis 0,75 / 0,76 (gradovi).

## Depopulacija, pravilo uspeha (najgora korpa >= 1,15 i preživi kontrolu veličine): PROLAZI
- Odnos procena/popis po trendu 2001-11 (< -40% ... >= 0%), opština: 1,68 / 1,26 / 1,09 / 1,00 / 0,89 / 0,92 (n 370 u najgoroj); županija 1,69.
- Bez županija sa zemljotresom: 1,62 opština / 1,81 županija.
- OLS log(odnos), klaster opština, kontrole log pop 2011, log zgrada, log površine. Rang promene (glavna varijanta): -0,32 -> -0,11 (p 1e-4) opština, -0,35 -> -0,13 županija. Bez zemljotresa -0,11 / -0,15, p <= 0,001. Odsečena [-0,6;1]: -0,27 -> -0,09 (p 0,02).
- Jaz prazneća (<-30%) minus stabilna (>-10%) unutar klase pop 2011, opština: <100 0,46 [0,35; 0,60], 100-250 0,28 [0,19; 0,47], 250-500 0,09 [-0,01; 0,29]. Županija: 0,52 / 0,47 / 0,08.
- Ograda: u Hrvatskoj su prazneća naselja skoro sva mala (625 od 725 u najgoroj grupi ispod 100 st. 2011, iznad 500 st. samo 8). Efekat je jak tamo gde ga ima, ali ne može da se pokaže na srednjim selima kao u Meksiku.

## Gradovi (ulaz za fazu 3)
7 naselja >= 50k: zbir procena/popis 0,26 opština / 0,24 županija. Zagreb 0,046 (120.453 zgrade, procena ~30k), Split 0,35/0,26, Osijek 0,40, Rijeka 0,49, Sesvete 0,62, Zadar 0,85, Pula 0,91.
Stabla ne ekstrapoliraju iznad onoga što vide u treningu: Zagreb je 4,4x veći od sledećeg (Split) i propada kad je van folda. Ovo je isti teški rep kao u Srbiji, samo gore.
