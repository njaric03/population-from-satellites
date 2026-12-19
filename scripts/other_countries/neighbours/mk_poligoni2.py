# Dodaje 1994, delove Skoplja (Skopje locality ∩ opstina) i pravi poligone MK 1:1
import duckdb, pandas as pd, geopandas as gpd, shapely, re
exec(open('scripts/other_countries/neighbours/mk_poligoni.py').read().split("m.to_csv")[0].replace("print(","(lambda *x:None)("))
src=open('scripts/other_countries/neighbours/mk_popis.py').read()
h=pd.read_csv('data/neighbours/raw/mk/mk1948_2002.csv'); h.columns=['k','pop']
h94=h[h.k.str.endswith(' 1994')].copy(); h94['pop94']=pd.to_numeric(h94['pop'],errors='coerce').fillna(0)
def split(s):
    s=re.sub(r'\s*[\d,]+\)','',s); mm=re.match(r'^(.*?)\s*\(([^()]*)\)\s*$',s.strip()); return (mm.group(1),mm.group(2)) if mm else (s,'')
h94[['ime','opst']]=h94.k.str.replace(' 1994$','',regex=True).apply(lambda s:pd.Series(split(s)))
h94['kn']=h94.ime.map(k); h94['ko']=h94.opst.map(k)
print('1994 zbir',h94.pop94.sum(),len(h94))
x=m.merge(h94[['kn','ko','pop94']].drop_duplicates(['kn','ko'],keep=False),on=['kn','ko'],how='left')
u=h94.drop_duplicates('kn',keep=False).set_index('kn').pop94
mi=x.pop94.isna(); x.loc[mi,'pop94']=x.loc[mi,'kn'].map(u)
G=gpd.GeoDataFrame(a.drop(columns='geometry'),geometry=shapely.from_wkb(a.geometry.map(bytes)),crs=4326).to_crs(32634)
reg=c.sql("""select a.geometry, map_extract(d.names.common,'en')[1] en from 'sus/raw/ov/division_area_balkan.parquet' a join 'sus/raw/ov/division.parquet' d on a.division_id=d.id
where a.country='MK' and a.subtype='county'""").df()
R=gpd.GeoDataFrame(reg.drop(columns='geometry'),geometry=shapely.from_wkb(reg.geometry.map(bytes)),crs=4326).to_crs(32634)
R['ko']=R.en.str.replace('Municipality of ','').map(k)
sk=G[G.ime=='Скопје'].geometry.iloc[0]
geoms={}
for i,r in x.iterrows():
    if r.Settlement.startswith('Skopje - '):
        rr=R[R.ko==r.ko]
        if len(rr): geoms[i]=sk.intersection(rr.geometry.iloc[0])
    elif pd.notna(r.division_id):
        geoms[i]=G[G.division_id==r.division_id].geometry.iloc[0]
x['nkey']=x.index
P=gpd.GeoDataFrame({'nkey':list(geoms)},geometry=list(geoms.values()),crs=32634)
P['area_km2']=P.area/1e6; P=P[P.area_km2>0]
ok=x.nkey.isin(P.nkey)
print('poligona',len(P),'| udeo pop21',round(x.Population[ok].sum()/x.Population.sum(),4),'| sa 2002 i 1994',round(x.Population[ok&x.pop02.notna()&x.pop94.notna()].sum()/x.Population.sum(),4))
print(P.merge(x[['nkey','Settlement','Population']],on='nkey').query("Settlement.str.startswith('Skopje')",engine='python')[['Settlement','Population','area_km2']].to_string())
x.to_csv('data/neighbours/raw/mk/mk_naselja_final.csv',index=False); P.to_parquet('data/neighbours/raw/mk/mk_poligoni.parquet')
