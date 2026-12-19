# Faza 3: da li gradovi suseda poprave gradove (Srbija + Hrvatska, 19.12.2026. noću)
HGB na log1p, 14 atributa, 5 semena, GroupKFold po opštini i po višoj jedinici (okrug / županija), foldovi samo nad "svojom" zemljom.
Varijante treninga: A samo svoja zemlja; B svoja + cela druga zemlja (uvek u treningu); C kontrola: druga zemlja bez naselja >= 20k,
dopunjena nasumičnim selima druge zemlje do istog broja redova; D svoja + samo naselja druge zemlje >= 20k.
Mera: zbir procena / zbir popisa za naselja >= 50k (RS 25, HR 7). Bez oznake zemlje među atributima.

## Ista osnova u obe zemlje
Srpski atributi preračunati istim kodom (scripts/other_countries/neighbours/rs_features.py = hr_features.py) na Overture 2026-12-16.0 i RPJ poligonima.
Prema starim (naselja_otisci_popis_adrese.csv): zgrada 5.117k prema 5.099k (+0,35%), korelacija log atributa 0,999-1,000. Razlika zanemarljiva.

## Rezultat (zbir za gradove >= 50k, prosek 5 semena ± sd)
| | A sama | B + sused | C kontrola | D + gradovi suseda |
|---|---|---|---|---|
| Srbija, opština | 0,627 ± 0,011 | 0,595 | 0,509 | 0,673 ± 0,007 |
| Srbija, okrug | 0,549 ± 0,033 | 0,570 | 0,454 | 0,618 ± 0,012 |
| Hrvatska, opština | 0,246 ± 0,029 | 0,456 | 0,186 | 0,567 ± 0,049 |
| Hrvatska, županija | 0,241 ± 0,014 | 0,458 | 0,196 | 0,539 ± 0,029 |
medAPE svih naselja se ne menja (29,5-32%).

Pravilo uspeha (bar 5 poena na oba protokola, za srpske gradove): NE PROLAZI. Cela Hrvatska u treningu: -3,2 / +2,1 poena.
Samo hrvatski gradovi: +4,6 / +6,9 (opština tik ispod praga). Za Hrvatsku obrnuto jako: srpski gradovi dižu zbir sa 0,25 na 0,46-0,57.
Kontrola C je ispod A u obe zemlje: dodata sela kvare gradove, pa dobitak u B i D dolazi od gradova suseda, ne od "više podataka".

Pojedinačno (opština, A -> D): Novi Sad 0,40 -> 0,46; Novi Beograd 0,31 -> 0,41; Zemun 0,38 -> 0,49; Zagreb 0,04 -> 0,15 (B 0,11); Split 0,35 -> 0,88; Rijeka 0,44 -> 0,97; Osijek 0,38 -> 0,95.

## Ograde
- Zagreb je jedno naselje od 664 hiljade, a Beograd je u popisu izdeljen na delove do 210 hiljada (Novi Beograd). Najveći srpski red je 4x manji od Zagreba, pa stablo ni sa Srbijom ne vidi ništa slično: HGB ne ekstrapolira.
- Srpska osnova ovde (0,63 / 0,55) je samo otisci + HGB; 0,89 / 0,81 iz ranijih rezultata je bogatiji model, nije uporedivo.
- Popisi su različite godine (RS 2022, HR 2021), labela je svaka svoja.

## Fajlovi
faza3_tabela.parquet (združena tabela, atributi već kroz log1p kao u modelu, kolone zemlja/opstina/visa/pop/ylog),
faza3_foldovi.parquet (zemlja, protokol, seme, fold, nkey = validacioni skup), faza3_predikcije.parquet (sve varijante), faza3_rezultati.csv, faza3.log.
