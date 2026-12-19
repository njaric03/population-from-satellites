# Popis 2001 po naseljima sa web.dzs.hr (SAS HTML, zupanija -> grad/opcina -> naselja)
import re, glob, requests, pandas as pd, html
from concurrent.futures import ThreadPoolExecutor
B="https://web.dzs.hr/Eng/censuses/Census2001/Popis/E01_01_01/"
D="data/neighbours/raw/hr/p2001/"
links=[]
for f in sorted(glob.glob(D+"z??.html")):
    links+=re.findall(r'href="(e01_01_01_zup\d\d-\d+\.html)"',open(f,encoding='latin-1').read())
links=sorted(set(links)); print('opstina',len(links))
def get(l):
    p=D+l
    try: return open(p,encoding='latin-1').read()
    except FileNotFoundError: pass
    r=requests.get(B+l,timeout=120); r.raise_for_status(); open(p,'w',encoding='latin-1').write(r.content.decode('latin-1')); return r.content.decode('latin-1')
with ThreadPoolExecutor(8) as ex: pages=list(ex.map(get,links))
rows=[]
for l,t in zip(links,pages):
    t=t.encode('latin-1').decode('cp1250',errors='replace').replace('\r','')
    trs=re.findall(r'<TR.*?</TR>',t,flags=re.S|re.I)
    title=None
    for tr in trs:
        tds=[html.unescape(re.sub(r'<[^>]+>','',x)).replace('\xa0',' ').strip() for x in re.findall(r'<TD.*?</TD>',tr,flags=re.S|re.I)]
        if len(tds)>=3 and tds[1]=='all' and tds[0]:
            v=int(tds[2].replace('.','')) if re.fullmatch(r'[\d.]+',tds[2]) else 0
            rows.append((l,tds[0],v))
df=pd.DataFrame(rows,columns=['stranica','ime','pop01'])
# prvi red na stranici je zbir grada/opstine
df['prvi']=~df.duplicated('stranica')
op=df[df.prvi][['stranica','ime']].rename(columns={'ime':'jls01'})
n=df[~df.prvi].merge(op,on='stranica')
n['zup']=n.stranica.str.slice(14,16)
print('naselja',len(n),'zbir',n.pop01.sum(),'zbir opstina',df[df.prvi].pop01.sum())
n.to_csv('data/neighbours/raw/hr/hr_2001_naselja.csv',index=False)
