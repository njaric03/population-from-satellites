# MK popis 2021 -> Overture locality poligoni (en ime + opstina iz hijerarhije)
import duckdb, pandas as pd, re, unicodedata, geopandas as gpd, shapely
c=duckdb.connect()
a=c.sql("""select a.division_id, a.geometry, d.names.primary ime, map_extract(d.names.common,'en')[1] en, d.hierarchies[1][-2].name par
from 'sus/raw/ov/division_area_balkan.parquet' a join 'sus/raw/ov/division.parquet' d on a.division_id=d.id
where a.country='MK' and a.subtype='locality'""").df()
CY=dict(zip("абвгдѓежзѕијклљмнњопрстќуфхцчџш",["a","b","v","g","d","gj","e","zh","z","dz","i","j","k","l","lj","m","n","nj","o","p","r","s","t","kj","u","f","h","c","ch","dzh","sh"]))
def lat(s): return "".join(CY.get(ch,ch) for ch in str(s).lower())
def k(s):
    s=re.sub(r'\s*[\d,]+\)','',str(s)).replace('Skopje part','Skopje'); s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()
    s=re.sub(r'[^a-z0-9]','',s)
    return s.replace('tsh','ch').replace('ts','c').replace('dzh','dj').replace('gj','g').replace('kj','k').replace('zh','z').replace('sh','s').replace('ch','c').replace('j','').replace('y','')
a['kn']=a.en.fillna(a.ime.map(lat)).map(lambda s:k(str(s).split(' / ')[0]))
a['ko']=a.par.map(lambda s:k(lat(str(s).replace('Општина ','')))).fillna('')
p=pd.read_csv('sus/raw/mk/mk_naselja_2021_2002.csv')
p['ko']=p.opst.map(k)
m=p.merge(a[['division_id','kn','ko']].drop_duplicates(['kn','ko'],keep=False),on=['kn','ko'],how='left')
print('ime+opstina',m.division_id.notna().sum())
u=a.drop_duplicates('kn',keep=False).set_index('kn').division_id
mi=m.division_id.isna(); m.loc[mi,'division_id']=m.loc[mi,'kn'].map(u)
m.loc[m.division_id.duplicated(keep=False)&m.division_id.notna(),'division_id']=None
ok=m.division_id.notna()
print('ukupno 1:1',ok.sum(),'od',len(m),'| udeo pop21',round(m.Population[ok].sum()/m.Population.sum(),4),'| sa 2002 i poligonom',round(m.Population[ok&m.pop02.notna()].sum()/m.Population.sum(),4))
print(m[~ok].sort_values('Population').tail(10)[['Settlement','Population']].to_string())
print(sorted(set(p.ko)-set(a.ko))[:20])
m.to_csv('sus/raw/mk/mk_naselja_poligoni.csv',index=False)
