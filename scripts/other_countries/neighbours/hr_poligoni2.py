# Popis HR -> Overture locality poligoni; za dupla imena bira najmanji poligon u istoj JLS (ili Gradu Zagrebu)
import duckdb, pandas as pd, geopandas as gpd, shapely, re, unicodedata, numpy as np
c=duckdb.connect()
a=c.sql("""select a.division_id, a.geometry, d.names.primary ime, d.hierarchies[1] h
from 'sus/raw/ov/division_area_balkan.parquet' a join 'sus/raw/ov/division.parquet' d on a.division_id=d.id
where a.country='HR' and a.subtype='locality'""").df()
g=gpd.GeoDataFrame(a.drop(columns='geometry'),geometry=shapely.from_wkb(a.geometry.map(bytes)),crs=4326).to_crs(3765)
g['area_km2']=g.area/1e6
def k(s): s=str(s).split(' – ')[0]; s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z0-9]','',s)
def kfull(s): s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z0-9]','',s)
g['kn']=g.ime.map(k); g['knf']=g.ime.map(kfull)
g['anc']=g.h.map(lambda h:{k(x['name']) for x in h[:-1]}|{k(x['name'].replace(' županija','')) for x in h[:-1]})
p=pd.read_csv('sus/raw/hr/hr_naselja_2021_2011_2001.csv')
p['knf']=p.naselje.map(kfull)
p['kj']=p.kj.fillna('gradzagreb').replace('zagreb','gradzagreb')
p=p.drop_duplicates(['zup','jls','naselje'])
byfull,byname={},{}
for i,r in g.iterrows(): byname.setdefault(r.kn,[]).append(i); byfull.setdefault(r.knf,[]).append(i)
zg=gpd.GeoSeries([shapely.box(15.75,45.6,16.25,45.97)],crs=4326).to_crs(3765).iloc[0]
g['u_zg']=g.representative_point().within(zg)
out=[]
for _,r in p.iterrows():
    cand=byfull.get(r.knf,[]) or byname.get(k(r.naselje),[])
    cj=[i for i in cand if r.kj in g.at[i,'anc'] or (r.kj=='gradzagreb' and 'gradzagreb' in g.at[i,'anc'])]
    if not cj and len(cand)==1: cj=cand
    if not cj: cj=[i for i in cand if r.kj=='gradzagreb' and g.at[i,'u_zg']]
    pick=min(cj,key=lambda i:g.at[i,'area_km2']) if cj else None
    out.append((r.zup,r.jls,r.naselje,pick,len(cj)))
o=pd.DataFrame(out,columns=['zup','jls','naselje','gidx','ncand'])
p=p.merge(o,on=['zup','jls','naselje'])
p['division_id']=p.gidx.map(lambda i:g.at[i,'division_id'] if pd.notna(i) else None)
p['area_km2']=p.gidx.map(lambda i:g.at[i,'area_km2'] if pd.notna(i) else np.nan)
dup=p.division_id.dropna().duplicated(keep=False)
print('naselja',len(p),'sa poligonom',p.division_id.notna().sum(),'| poligon deljen',dup.sum())
p.loc[p.division_id.isin(p.division_id[p.division_id.duplicated()]),'division_id']=None
ok=p.division_id.notna()
print('konačno 1:1',ok.sum(),'udeo pop21',round(p.pop21[ok].sum()/p.pop21.sum(),4))
for n in ['Zagreb','Split','Rijeka','Osijek','Sesvete','Zadar']:
    print(n, p[p.naselje==n][['pop21','area_km2']].values.tolist())
print(p[~ok].sort_values('pop21').tail(6)[['naselje','zup','pop21','ncand']])
sel=g.loc[p.gidx[ok].astype(int)].copy(); sel['nkey']=p.index[ok].values
p.to_csv('sus/raw/hr/hr_naselja_final.csv',index_label='nkey')
sel[['nkey','division_id','area_km2','geometry']].to_parquet('sus/raw/hr/hr_poligoni.parquet')
