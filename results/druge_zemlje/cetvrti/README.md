# Koliko rezultat za gradove zavisi od toga kako je popisna jedinica isečena (19.12.2026. uveče)
Isti protokol kao faza 3 (../rezultati_faza3/README.md): HGB, 14 atributa, 5 semena, GroupKFold po opštini i po višoj jedinici, varijante A/B/C/D.
Kod: scripts/other_countries/neighbours/feat_poligoni.py (isti kod atributa, poligoni kao argument), scripts/other_countries/neighbours/faza3_varijante.py (argument cetvrti | beograd).

## Izvori
- Popis 2021 po 17 gradskih četvrti Grada Zagreba: DZS popis_2021-stanovnistvo_po_naseljima.xlsx, list "2." (potvrđeno otvaranjem), zbir 767.131 = ceo Grad Zagreb (svih 70 naselja, uklj. Sesvete).
- Granice četvrti: Grad Zagreb, data.zagreb.hr, RPJ_GC.shp (rpj_gc.zip, EPSG:3765, 17 poligona, datum 2025-02-03, Otvorena dozvola). Host data.zagreb.hr odobren 19.12. Overture ima samo 4 četvrti.
- Atributi po četvrti: 171.677 zgrada (zbir 70 naselja Grada Zagreba 171.602).
- Beograd celina: unija RPJ poligona 10 delova "БЕОГРАД (...)" (388,6 km², 180.829 zgrada, atributi preračunati nad unijom), pop 1.197.714.
- Split, Rijeka, Osijek po kotarima: nije rađeno.

## 1. Zagreb po četvrtima (17 redova umesto 70 naselja Grada Zagreba; četvrti uvek u istom foldu)
Grad Zagreb ukupno, procena / 767.131 (opština / županija):
| | A sama | B + Srbija | C kontrola | D + srpski gradovi |
|---|---|---|---|---|
| 70 naselja (faza 3) | 0,125 / 0,135 | 0,213 / 0,209 | 0,112 / 0,120 | 0,245 / 0,245 |
| 17 četvrti | 0,444 / 0,515 | 0,613 / 0,619 | 0,370 / 0,407 | 0,757 / 0,744 |
Samo sečenje Zagreba diže ga 3,5 do 3,8 puta, više nego bilo koje dodavanje suseda u fazi 3.
Hrvatska, zbir za redove >= 50k (sada 10 četvrti + Rijeka, Split, Osijek, Zadar, Pula): A 0,449/0,458, B 0,707/0,723, C 0,373/0,377, D 0,896/0,858 (u fazi 3: 0,246/0,241 ... 0,567/0,539).
Ostali hrvatski gradovi >= 50k bez Zagreba: A 0,555/0,519, B 0,857/0,899, D 1,075/1,013 (D malo precenjuje).
Po četvrti (A, opština): od 0,19 (Sesvete) do 1,47 (Gornji grad - Medveščak); Novi Zagreb - istok i Trešnjevka - jug (blokovi) ostaju niski i u D (0,30 / 0,32), centar Donji grad pada u B i C (0,32 / 0,20). Cela tabela u f3_cetvrti.log i f3_cetvrti_predikcije.parquet.

## 2. Beograd kao celina (1 red umesto 10 delova)
Beograd ceo, procena / 1.197.714: A 0,048 / 0,049, B 0,054 / 0,046, C 0,031 / 0,027, D 0,081 / 0,092.
Isti Beograd kao zbir 10 delova (faza 3): A 0,534 / 0,353, D 0,573 / 0,463.
Srbija, zbir za naselja >= 50k (sada 18 redova): A 0,364 / 0,366 (sa delovima 0,627 / 0,549), D 0,440 / 0,420.
Beograd u jednom komadu propada tačno kao Zagreb u jednom komadu (0,048 prema 0,046).

## Zaključak
Rezultat za gradove skoro potpuno zavisi od toga kako je popisna jedinica isečena: isti grad, isti model i isti atributi daju 5% ili 45-53% zavisno od toga da li je jedan red ili desetak. To je ekstrapolacija stabla iznad maksimuma iz treninga, a ne nešto specifično za Hrvatsku ili Srbiju.
Poređenja gradova između zemalja imaju smisla samo na sličnim jedinicama (četvrti / delovi do ~200k).

## Fajlovi (isti format kao faza3_*)
f3_cetvrti_tabela.parquet, f3_cetvrti_foldovi.parquet, f3_cetvrti_predikcije.parquet, f3_cetvrti_rezultati.csv;
f3_beograd_* isto; zg_cetvrti.parquet (poligoni), zg_cetvrti_feat.parquet, bg_unija.parquet, bg_unija_feat.parquet.
