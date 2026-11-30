"""Per group of every tree ensemble of the full index (allvars_direct), as final_structure.py: trees, blocks, cells, MST weight,
stored changes, saved leaves (checkpoints), log bytes.  Usage: av_groups.py <dataset> <family>"""
import glob, os, pickle, sys
import pandas as pd
W = "/mnt/data/yingli/counterprovenance"; ds, fam = sys.argv[1], sys.argv[2]
R = "repo_final_lrf" if fam == "RF" else "repo_final"
sys.path.insert(0, f"{W}/{R}"); sys.path.insert(0, f"{W}/{R}/experiments")
from counterprovenance.native_cells import LogCellIndex
d = f"{W}/{R}/results/indexes/{ds}_{fam}_t1000_b2e+07_p2e+10_m50000000_s1024_direct"
rows = []
for f in sorted(glob.glob(d + "/*.pkl")):
    if f.endswith(".tl.pkl"): continue
    index, info = pickle.load(open(f, "rb")); node = os.path.basename(f)[:-4]
    for gi, leaf in enumerate(getattr(index, "_fast_leaves", None) or []):
        c = leaf.cells
        if not isinstance(c, LogCellIndex): raise SystemExit(f"{f}: group {gi} is not a log")
        F, g, K = int(c.stats.faces), int(c.stats.slots), int(c.overlay.grid_cells)
        rows.append(dict(dataset=ds, family=fam, file=node, group=gi, trees=g, blocks=K, cells=F, omega=float(c.stats.tree_weight),
                         changes=int(c.log.changes), ckpt=int(len(c.log.snap)), log_bytes=int(c.log.nbytes)))
    del index
pd.DataFrame(rows).to_csv(f"{W}/results_av_groups/{ds}_{fam}.csv", index=False)
print(ds, fam, len(rows), "groups", flush=True)
