# Overture buildings for several lon/lat boxes via HTTP range requests (logic copied from
# population-from-satellites scripts/signals/undetected_buildings.py, multi-box variant).
import io, sys, time, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq, requests
import xml.etree.ElementTree as ET

BASE = "https://overturemaps-us-west-2.s3.amazonaws.com/"
COLS = ["id", "geometry", "bbox"]
FOOTER_GUESS = 2_000_000
OUT = Path("data/mexico/raw/overture")

def list_keys(prefix):
    keys, token = [], None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token: params["continuation-token"] = token
        r = requests.get(BASE, params=params, timeout=120); r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s:Contents", ns):
            keys.append((c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)))
        if root.find("s:IsTruncated", ns).text != "true": return keys
        token = root.find("s:NextContinuationToken", ns).text

class RangeFile(io.RawIOBase):
    def __init__(self, url, size, s):
        self.url, self.size, self.s, self.p, self.chunks, self.n_bytes = url, size, s, 0, [], 0
    def fetch(self, start, end):
        for a in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end-1}"}, timeout=300)
                r.raise_for_status()
                if len(r.content) != end - start: raise IOError("short read")
                self.chunks.append((start, r.content)); self.n_bytes += end - start; return
            except Exception:
                if a == 5: raise
                time.sleep(2 ** a)
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0):
        self.p = o if w == 0 else (self.p + o if w == 1 else self.size + o); return self.p
    def readinto(self, b):
        n = min(len(b), self.size - self.p)
        for start, data in self.chunks:
            if start <= self.p and self.p + n <= start + len(data):
                off = self.p - start; b[:n] = data[off:off+n]; self.p += n; return n
        self.fetch(self.p, self.p + n); return self.readinto(b)

def inter(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]

def fetch_file(key, size, boxes, out):
    if out.exists(): return {"key": key, "skipped": True}
    s = requests.Session(); f = RangeFile(BASE + key, size, s)
    f.fetch(max(0, size - FOOTER_GUESS), size)
    md = pq.ParquetFile(f).metadata
    rg0 = md.row_group(0); names = {rg0.column(j).path_in_schema: j for j in range(rg0.num_columns)}
    keep = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        st = [rg.column(names[k]).statistics for k in ("bbox.xmin","bbox.ymin","bbox.xmax","bbox.ymax")]
        ext = (st[0].min, st[1].min, st[2].max, st[3].max)
        if any(inter(ext, b) for b in boxes.values()): keep.append(i)
    want = [j for p, j in names.items() if p.split(".")[0] in COLS]
    n = 0; writer = None
    for i in keep:
        rg = md.row_group(i)
        for j in want:
            c = rg.column(j); start = c.data_page_offset
            if c.dictionary_page_offset is not None: start = min(start, c.dictionary_page_offset)
            f.fetch(start, start + c.total_compressed_size)
        t = pq.ParquetFile(f).read_row_group(i, columns=COLS); f.chunks = []
        bb = t.column("bbox")
        cx = pc.divide(pc.add(pc.struct_field(bb,"xmin"), pc.struct_field(bb,"xmax")), 2)
        cy = pc.divide(pc.add(pc.struct_field(bb,"ymin"), pc.struct_field(bb,"ymax")), 2)
        # keep a building once, if its bbox centre is within NEAR_DEG of an ITER 2020 locality;
        # "box" = state (ENTIDAD) of the nearest locality
        d, ix = TREE.query(np.c_[cx.to_numpy(zero_copy_only=False), cy.to_numpy(zero_copy_only=False)], distance_upper_bound=NEAR_DEG)
        ok = np.isfinite(d)
        if ok.any():
            tt = t.filter(pa.array(ok)).append_column("box", pa.array(ENT[ix[ok]]))
            if writer is None: writer = pq.ParquetWriter(out.with_suffix(".part"), tt.schema, compression="zstd")
            writer.write_table(tt); n += tt.num_rows
        del t
    if writer is not None:
        writer.close(); out.with_suffix(".part").rename(out)
    else:
        out.write_bytes(b"")
    return {"key": key, "rg": md.num_row_groups, "kept": len(keep), "rows": n, "bytes": f.n_bytes}

import numpy as np
from scipy.spatial import cKDTree
NEAR_DEG = float(__import__('os').environ.get('NEAR_DEG', '0.03'))
_it = pd.read_parquet("data/mexico/out/iter_panel.parquet", columns=["ENTIDAD","lon","lat"])
TREE = cKDTree(np.c_[_it.lon.values, _it.lat.values]); ENT = np.array([f"{e:02d}" for e in _it.ENTIDAD])

if __name__ == "__main__":
    release = sys.argv[1]; boxes = json.loads(sys.argv[2]); tag = sys.argv[3]
    od = OUT / tag; od.mkdir(parents=True, exist_ok=True)
    keys = list_keys(f"release/{release}/theme=buildings/type=building/")
    print(release, len(keys), "files", flush=True)
    t0, tot, log = time.time(), 0, []
    def job(ks): k, sz = ks; return fetch_file(k, sz, boxes, od / (Path(k).name.split("-c000")[0] + ".parquet"))
    with ThreadPoolExecutor(int(__import__('os').environ.get('NT','4'))) as ex:
        for i, r in enumerate(ex.map(job, keys)):
            log.append(r); tot += r.get("bytes", 0)
            if i % 25 == 0: print(f"{i}/{len(keys)} {tot/1e9:.2f} GB {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(log).to_csv(od / "fetch_log.csv", index=False)
    print("done", tot/1e9, "GB", time.time()-t0, "s", "rows", sum(r.get("rows",0) for r in log))
