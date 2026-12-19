import pandas as pd, re, unicodedata
d='data/neighbours/raw/mk/'
a=pd.read_csv(d+'mk2021.csv'); a=a.iloc[1:]; a=a[a.Settlement!='Skopje (City of Skopje)']
for c in ['Population','Households','Dwellings']: a[c]=pd.to_numeric(a[c],errors='coerce').fillna(0)
print('2021',len(a),a.Population.sum())
h=pd.read_csv(d+'mk1948_2002.csv'); h.columns=['k','pop']
h=h[h.k.str.endswith(' 2002')].copy()
h['pop']=pd.to_numeric(h['pop'],errors='coerce').fillna(0)
print('2002 redova',len(h),h['pop'].sum())
def split(s):
    s=re.sub(r'\s*[\d,]+\)','',s); m=re.match(r'^(.*?)\s*(?:\d\))?\s*\(([^()]*)\)\s*(?:2002)?$',s.strip()); return (m.group(1),m.group(2)) if m else (s,'')
def k(s): s=re.sub(r'\s*[\d,]+\)','',str(s)).replace('Skopje part','Skopje'); s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower(); s=re.sub(r'[^a-z0-9]','',s); return s.replace('tsh','ch').replace('ts','c').replace('dzh','dj').replace('gj','g').replace('kj','k').replace('zh','z').replace('sh','s').replace('ch','c').replace('j','').replace('y','')
a[['ime','opst']]=a.Settlement.apply(lambda s:pd.Series(split(s)))
h[['ime','opst']]=h.k.str.replace(' 2002$','',regex=True).apply(lambda s:pd.Series(split(s)))
a['kn']=a.ime.map(k); h['kn']=h.ime.map(k)
print(h.head(3)); print(a.head(3))
m=a.merge(h[['kn','opst','pop']].rename(columns={'opst':'opst02','pop':'pop02'}).drop_duplicates('kn',keep=False),on='kn',how='left')
print('spojeno po jedinstvenom imenu',m.pop02.notna().sum(),'od',len(m),'dup imena 2021',a.kn.duplicated().sum())
m.to_csv(d+'mk_naselja_2021_2002.csv',index=False)
