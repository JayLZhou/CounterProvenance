"""Per tree ensemble of the full index (allvars_direct): blocks with one group (from the trees), cells (faces), the bytes
of the cell values and of the leaves (logs), and the leaves of the cells of the groups, i.e., sum of cells x trees per group,
the input of the lower bound on CellTable.  Usage: av_parts.py <dataset> <family>; writes results_av_parts/<ds>_<fam>.csv"""
import glob, math, os, pickle, sys
import numpy as np, pandas as pd
W = "/mnt/data/yingli/counterprovenance"; ds, fam = sys.argv[1], sys.argv[2]
R = "repo_final_lrf" if fam == "RF" else "repo_final"
sys.path.insert(0, f"{W}/{R}"); sys.path.insert(0, f"{W}/{R}/experiments")
san = lambda s: str(s).replace("/", "_").replace(" ", "_")
scm = pickle.load(open(f"{W}/{R}/results/allvars/cache/{ds}_{fam}.pkl", "rb"))["scm"]
one = {}
for n, ens in scm.ensembles.items():
    k = len(scm.parents[n]); thr = [set() for _ in range(k)]
    for t in ens.trees:
        fe, th = np.asarray(t.feature), np.asarray(t.threshold)
        for a in range(k): thr[a].update(th[fe == a].tolist())
    one[san(n)] = float(math.prod(len(s) + 1 for s in thr))
del scm
d = f"{W}/{R}/results/indexes/{ds}_{fam}_t1000_b2e+07_p2e+10_m50000000_s1024_direct"
rows = []
for f in sorted(glob.glob(d + "/*.pkl")):
    if f.endswith(".tl.pkl"): continue
    node = os.path.basename(f)[:-4]
    index, info = pickle.load(open(f, "rb")); st = index.stats
    ctl = 0; ng = 0
    for leaf in (getattr(index, "_fast_leaves", None) or []):
        c = leaf.cells; ctl += int(c.stats.faces) * int(c.stats.slots); ng += 1
    rows.append(dict(dataset=ds, family=fam, file=node, one_group_blocks=one.get(node, float("nan")), faces=int(st.faces), leaf_bytes=int(st.leaf_bytes),
                     packed=int(st.packed_bytes), map_bytes=int(st.map_bytes), ct_leaves=ctl, ngroups=len(index.groups), nleaves=ng))
    del index
pd.DataFrame(rows).to_csv(f"{W}/results_av_parts/{ds}_{fam}.csv", index=False)
print(ds, fam, len(rows), "ensembles", sum(np.isnan(r["one_group_blocks"]) for r in rows), "without one-group blocks", flush=True)
