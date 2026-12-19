import glob, os, pyarrow.parquet as pq, pyarrow.compute as pc
src = "data/mexico/raw/overture/mx"; dst = "data/mexico/raw/overture/po_drzavi"
W = {}
for f in sorted(glob.glob(f"{src}/*.parquet")):
    if not os.path.getsize(f): continue
    pf = pq.ParquetFile(f)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["id","geometry","box"])
        for s in pc.unique(t["box"]).to_pylist():
            tt = t.filter(pc.equal(t["box"], s)).drop(["box"])
            if s not in W: W[s] = pq.ParquetWriter(f"{dst}/{s}.parquet", tt.schema, compression="zstd")
            W[s].write_table(tt)
for w in W.values(): w.close()
print("states", len(W))
