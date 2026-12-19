import pandas as pd, re, unicodedata
d='data/neighbours/raw/hr/'
x=pd.read_excel(d+'popis_2021-stanovnistvo_po_naseljima.xlsx',sheet_name='1.',header=None)
print(x.iloc[7].tolist())
h=x.iloc[7].tolist()
x=x.iloc[8:]
n21=x[x[5].notna() & (x[6]=='sv.')].copy()
n21=n21[[0,4,5,8]].rename(columns={0:'zup',4:'jls',5:'naselje',8:'pop21'}); print(n21[pd.to_numeric(n21.pop21,errors='coerce').isna()].head()); n21['pop21']=pd.to_numeric(n21.pop21,errors='coerce').fillna(0)
print(len(n21), n21.pop21.sum()); print(n21.head())
tot=x[x[0]=='Republika Hrvatska'].iloc[0,8]; print('RH',tot)
y=pd.read_excel(d+'Nas_01_EN.xls',header=None).iloc[3:]
n11=y[y[3].notna() & (y[3]!='TOTAL') & (y[4]=='All')][[0,2,3,5]].rename(columns={0:'zup',2:'jls',3:'naselje',5:'pop11'}); n11['pop11']=pd.to_numeric(n11.pop11,errors='coerce').fillna(0)
print(len(n11), n11.pop11.sum())
def k(s): s=str(s).split(' – ')[0].split(' - ')[0]; s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower(); return re.sub(r'[^a-z0-9]','',s)
n21['kj']=n21.jls.map(k); n21['kn']=n21.naselje.map(k)
n11['kj']=n11.jls.map(k); n11['kn']=n11.naselje.map(k)
print('dup21',n21.duplicated(['kj','kn']).sum(),'dup11',n11.duplicated(['kj','kn']).sum())
m=n21.merge(n11[['kj','kn','pop11']],on=['kj','kn'],how='left')
print('spojeno 2011',m.pop11.notna().sum(),'od',len(m), 'pop21 spojenih', m.loc[m.pop11.notna(),'pop21'].sum())
# fallback samo po imenu naselja kad je jedinstveno u zemlji
u=n11.drop_duplicates('kn',keep=False).set_index('kn').pop11
miss=m.pop11.isna(); m.loc[miss,'pop11']=m.loc[miss,'kn'].map(u)
print('posle fallbacka',m.pop11.notna().sum())
m.to_csv('data/neighbours/raw/hr/hr_naselja_2021_2011.csv',index=False)
print(m[m.pop11.isna()].sort_values('pop21',ascending=False).head(10))
