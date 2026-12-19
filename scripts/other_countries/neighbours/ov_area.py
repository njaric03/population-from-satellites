# Overture division_area za Balkan preko HTTP range citanja (po uzoru na meksiko/kod/overture_fetch.py)
import io, sys, time, requests, xml.etree.ElementTree as ET
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, "scripts/other_countries/mexico")
B="https://overturemaps-us-west-2.s3.amazonaws.com/"
ns={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}
BOX=(13.0,40.5,30.0,48.7)
CC={'HR','BG','RO','MK','ME','BA','HU','RS'}
class RF(io.RawIOBase):
    def __init__(s,url,size): s.url,s.size,s.p,s.ch,s.S=url,size,0,[],requests.Session()
    def fetch(s,a,b):
        for k in range(6):
            try:
                r=s.S.get(s.url,headers={"Range":f"bytes={a}-{b-1}"},timeout=300);r.raise_for_status()
                assert len(r.content)==b-a; s.ch.append((a,r.content));return
            except Exception:
                if k==5: raise
                time.sleep(2**k)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else (s.p+o if w==1 else s.size+o); return s.p
    def readinto(s,b):
        n=min(len(b),s.size-s.p)
        for a,d in s.ch:
            if a<=s.p and s.p+n<=a+len(d): o=s.p-a;b[:n]=d[o:o+n];s.p+=n;return n
        s.fetch(s.p,s.p+n); return s.readinto(b)
r=requests.get(B,params={"list-type":"2","prefix":"release/2026-12-16.0/theme=divisions/type=division_area/"});root=ET.fromstring(r.content)
keys=[(c.find("s:Key",ns).text,int(c.find("s:Size",ns).text)) for c in root.findall("s:Contents",ns)]
tabs=[]
for key,size in keys:
    f=RF(B+key,size); f.fetch(max(0,size-3_000_000),size)
    pf=pq.ParquetFile(f); md=pf.metadata
    rg0=md.row_group(0); names={rg0.column(j).path_in_schema:j for j in range(rg0.num_columns)}
    keep=[]
    for i in range(md.num_row_groups):
        rg=md.row_group(i); st=[rg.column(names[k]).statistics for k in ("bbox.xmin","bbox.ymin","bbox.xmax","bbox.ymax")]
        if st[0].min<=BOX[2] and st[2].max>=BOX[0] and st[1].min<=BOX[3] and st[3].max>=BOX[1]: keep.append(i)
    print(key.split('/')[-1][:20],md.num_row_groups,len(keep),flush=True)
    cols=["id","geometry","country","subtype","class","division_id","names","region","bbox","is_land","is_territorial","admin_level"]
    cols=[c for c in cols if c in pf.schema_arrow.names]
    for i in keep:
        rg=md.row_group(i)
        for j in range(rg.num_columns):
            c=rg.column(j)
            if c.path_in_schema.split('.')[0] in cols:
                a=c.data_page_offset
                if c.dictionary_page_offset is not None: a=min(a,c.dictionary_page_offset)
                f.fetch(a,a+c.total_compressed_size)
        t=pf.read_row_group(i,columns=cols)
        t=t.filter(pc.is_in(t.column("country"),pa.array(sorted(CC))))
        if t.num_rows: tabs.append(t)
T=pa.concat_tables(tabs,promote_options="default")
pq.write_table(T,"data/neighbours/raw/ov/division_area_balkan.parquet")
print(T.num_rows)
