# Susedi, faza 1: šta stvarno postoji (19.12.2026. uveče)

Sve ispod "potvrđeno" je otvoreno i prebrojano, zbirovi upoređeni sa zvaničnim totalom.
Hostovi sa kojih je skidano: podaci.dzs.hr, web.dzs.hr, dzs.gov.hr,
data.gov.hr, www.nsi.bg, infostat.nsi.bg, makstat.stat.gov.mk, www.stat.gov.mk, www.ksh.hu,
nepszamlalas2022.ksh.hu, www.monstat.org.

| Zemlja | 1. poslednji popis po naselju | 2. raniji popis | 3. stanovi | 4. poligoni | Host |
|---|---|---|---|---|---|
| Hrvatska | POTVRĐENO: 2021, 6.757 naselja, zbir 3.871.833 (= RH) | POTVRĐENO: 2011 Nas_01_EN.xls, 6.756 naselja, 4.284.889 (= RH); spoj 6.709/6.757 po opštini+imenu | Po naselju samo stambene jedinice ukupno (PDF prvih rezultata). Nastanjeni/prazni/za odmor POTVRĐENO samo po gradu/opštini (556) | POTVRĐENO preko Overture/OSM (DGU uvoz): 7.026 poligona, 6.702 naselja tačno 1 poligon = 95,7% stanovništva | prolazi |
| Rumunija | POTVRĐENO (posredno): INS RPL 2021 po selima, 13.596 sela, SIRUTA, preko GitHub skupa dorinspoaller/recensamant-ro-2011-2021 (CC BY 4.0, izvor INS); zbir UAT 19.053.815 = INS | POTVRĐENO isto mesto: 2011 za 13.540 sela, UAT 20.121.641 = INS | Po UAT (3.181): ukupno i nastanjeni stanovi 2021 | Poligoni samo za UAT (Overture 3.179 = sve opštine). Sela su TAČKE (lat/lng, 171 bez) pa zgrade treba deliti tačkama unutar opštine, kao Meksiko lpr | github prolazi; INS (recensamantromania.ro) nije tražen |
| S. Makedonija | POTVRĐENO: 2021 PxWeb API, 1.781 naselje (bez zbirnog reda Skoplja), 1.836.713 (= total), plus domaćinstva i stanovi po naselju | POTVRĐENO: 2002 (i 1948-1994), 1.795 redova, 2.022.547 (= 2002); spoj 1.644/1.781, 91,7% stanovništva (Skoplje deljeno drugačije 2002) | Stanovi ukupno + domaćinstva po naselju (prazni ≈ stanovi minus domaćinstva) | Overture 1.746 poligona (od ~1.780); spoj sa popisom NIJE rađen (ćirilica/latinica) | prolazi (makstat API) |
| Mađarska | POTVRĐENO: KSH Helységnévtár 2026, list "Településrészek": popisna populacija 2022 po delovima naselja, 3.178 šifara, zbir 9.603.035; list 1 ima procenu 2025 i broj stanova po naselju | NIJE NAĐENO: 2011 po naselju (stari hnt fajlovi 404); treba tražiti na nepszamlalas2011 / KSH | Broj stanova po naselju i po delu naselja (bez nastanjenosti) | Overture 3.161 poligona (naselje = LAU, ~3.155) | www.ksh.hu prolazi |
| Bugarska | BLOKIRANO: nsi.bg i infostat.nsi.bg vraćaju Cloudflare 429 / "error 1027" automatskom pristupu iako je host dozvoljen. Nije zaobilaženo | isto | isto | Overture samo 2.051 lokalitet od ~5.250 (opštine 265 sve) | Cloudflare blok |
| Crna Gora | SAMO IZ OPISA: popis 2023 izgleda samo po opštinama na data.gov.me (host nije dozvoljen); po naseljima nije nađen fajl | 2011 po naseljima postoji (iz opisa) | SAMO IZ OPISA: saopštenja o stanovima (PDF) | Overture 332 od ~1.250 | monstat prolazi, data.gov.me nije tražen |
| BiH | NEMA svežeg: poslednji popis 2013 | 1991 | - | Overture: 120 opština, 3.752 "neighborhood" | nije tražen |

Za sve: Overture divisions 2026-12-16 (podaci/division_area_balkan.parquet, 8 zemalja uklj. RS, iz S3 range čitanjem).
Uzgred: Srbija ima 4.734 OSM poligona naselja (popis 4.720).

## Hrvatska, dopune
- Popis 2001 po naseljima POTVRĐEN: web.dzs.hr/Eng/censuses/Census2001/Popis/E01_01_01/ (SAS HTML, 546 stranica gradova/opština), 6.758 naselja, zbir 4.437.387 (RH 4.437.460, razlika 73). Spoj sa 2021+2011: 6.629 od 6.757 naselja ima sva tri popisa = 98,4% stanovništva 2021. Fajl podaci/hr_naselja_2021_2011_2001.csv, kod kod/hr_2001.py + hr_spoj_2001.py. Korpe mogu po 2001-2011 kao u Srbiji.
- Ko ispada iz poligona (53 naselja, 4,3% stanovništva): nije sistematski ni grad ni selo. 16 ispod 100 st., 22 od 100 do 999, 13 od 1.000 do 9.999, i dva velika: Osijek (75.535, dva Overture poligona istog imena) i Sesvete (55.313, nema locality poligona). Ostalo su greške spoja (Podstrana – X, dvojezična imena, duplikati imena u opštini), popravljivo ručno. Za fazu 3 (gradovi) Osijek i Sesvete moraju da se reše pre testa.
- Zemljotresi 2020: Zagreb (22.3.2020; Grad Zagreb, Zagrebačka, Krapinsko-zagorska) i Petrinja (29.12.2020; Sisačko-moslavačka, delom Zagrebačka i Karlovačka). Popis je 2021 (referentni dan 31.8.2021). U fazi 2 glavna brojka se ponavlja bez tih županija.

## Predlog za fazu 2
Hrvatska ispunjava 1, 2 i 4 i ide prva. Makedonija ispunjava 1 i 2, poligoni postoje, treba samo spoj imena (ćirilica).
Rumunija ima najveći uzorak (11.586 sela >=100 st.) ali sa tačkama umesto poligona, kao Meksiko.
Mađarska čeka 2011. Bugarska je blokirana (Cloudflare), Crna Gora i BiH otpadaju za sad.

## Fajlovi
- podaci/hr_naselja_2021_2011.csv, hr_naselja_poligoni.csv (division_id iz Overture-a)
- podaci/mk2021.csv, mk_naselja_2021_2002.csv
- podaci/ro_sate_2011_2021.csv, ro_uat_2011_2021.csv (kopija GitHub skupa, commit 2026-10-04)
- podaci/izvorni/ (DZS xlsx/xls, KSH xlsx, MK 1948-2002 csv)
- kod/hr_popis.py, hr_poligoni.py, mk_popis.py, ov_area.py

## Stanje 19.12.2026. kasno (zatvoreno)
Faza 2 Hrvatska: rezultati_hr/ (depopulacija prolazi). Faza 2 Makedonija: rezultati_mk/ (pošten negativan primer, slabi podaci).
Faza 3 Srbija + Hrvatska: rezultati_faza3/ (pravilo za srpske gradove ne prolazi; hrvatski gradovi se jako poprave).
Rumunija, Mađarska i Bugarska nisu rađene.
