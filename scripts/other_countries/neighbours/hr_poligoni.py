import duckdb, pandas as pd, re, unicodedata
c=duckdb.connect()
c.sql("install spatial; load spatial;") if False else None
a=c.sql("""select a.division_id, d.names.primary ime, d.subtype, d.hierarchies[1] h, d.wikidata, d.population ov_pop
from 'sus/raw/ov/division_area_balkan.parquet' a join 'sus/raw/ov/division.parquet' d on a.division_id=d.id
where a.country='HR' and a.subtype='locality'""").df()
def k(s): s=str(s).split(' – ')[0].split(' - ')[0]; s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z0-9]','',s)
a['kn']=a.ime.map(k)
a['county']=a.h.map(lambda h:[x['name'] for x in h if x['subtype']=='county'])
a['kj']=a.county.map(lambda l:k(l[-1]) if len(l) else '')
print(a[['ime','county']].head()); print(len(a))
p=pd.read_csv('sus/raw/hr/hr_naselja_2021_2011.csv'); p['kj']=p.kj.fillna('zagreb')
# Grad Zagreb naselja nemaju jls
m=p.merge(a[['division_id','kn','kj','ov_pop']],on=['kj','kn'],how='left')
print('po jls+ime',m.division_id.notna().sum())
u=a.drop_duplicates('kn',keep=False).set_index('kn').division_id
miss=m.division_id.isna(); m.loc[miss,'division_id']=m.loc[miss,'kn'].map(u)
print('+jedinstveno ime',m.division_id.notna().sum(),'od',len(m),'| pop21 pokriveno',m.loc[m.division_id.notna(),'pop21'].sum()/m.pop21.sum())
print('dvostruko dodeljeni poligoni',m.division_id.dropna().duplicated().sum())
print('ov_pop == popis 2021:',(m.ov_pop==m.pop21).mean(), ' == 2011:',(m.ov_pop==m.pop11).mean())
m.to_csv('sus/raw/hr/hr_naselja_poligoni.csv',index=False)
