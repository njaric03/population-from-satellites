import pandas as pd, re, unicodedata
def k(s): s=str(s).split(' – ')[0].split(' - ')[0]; s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z0-9]','',s)
n=pd.read_csv('sus/raw/hr/hr_2001_naselja.csv'); n['kn']=n.ime.map(k); n['kj']=n.jls01.str.replace(r'^(Municipality|Town|City of)\s+','',regex=True).map(k)
p=pd.read_csv('sus/raw/hr/hr_naselja_2021_2011.csv'); p['kj']=p.kj.fillna('zagreb')
m=p.merge(n[['kn','kj','pop01']].drop_duplicates(['kn','kj'],keep=False),on=['kn','kj'],how='left')
print('jls+ime',m.pop01.notna().sum())
u=n.drop_duplicates('kn',keep=False).set_index('kn').pop01
mi=m.pop01.isna(); m.loc[mi,'pop01']=m.loc[mi,'kn'].map(u)
ok=m.pop01.notna()&m.pop11.notna()
print('+jedinstveno',m.pop01.notna().sum(),'od',len(m),'| sa 2011 i 2001',ok.sum(),'| udeo pop21',round(m.loc[ok,'pop21'].sum()/m.pop21.sum(),4))
print('sanity: medijana |2011/2001-1| =',round(((m.pop11/m.pop01)-1).abs()[ok&(m.pop01>=100)].median(),3))
m.to_csv('sus/raw/hr/hr_naselja_2021_2011_2001.csv',index=False)
