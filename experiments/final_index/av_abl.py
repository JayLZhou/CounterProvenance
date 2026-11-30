import glob, numpy as np, pandas as pd
W = "/mnt/data/yingli/counterprovenance"
ORDER = "concrete light_tunnel ailerons pol elevators jdk baf mslr postgres census1990 susy methane higgs airline nyc_taxi".split()
AB = dict(zip(ORDER, "CON LT AIL POL ELE JDK BAF MSLR PG CEN SUSY MET HIG AIR NYC".split()))
def prep(G):
    slot_w = np.where(G.trees <= 256, 1, np.where(G.trees <= 65536, 2, 4))
    G["item_w"] = np.where(G.changes + G.ckpt > 0, (G.log_bytes - G.changes * slot_w) / (G.changes + G.ckpt).clip(lower=1), np.nan)
    G["w"] = np.round(G.item_w).clip(1, 4).fillna(2); G["flat"] = G.cells * G.trees * G.w; G["ctl"] = G.cells * G.trees
    return G
# old set, to reproduce 4.3 and 52
O = prep(pd.concat([pd.read_csv(f) for f in glob.glob(f"{W}/repo_final_abl/results/structure_final/*_groups.csv") if __import__("os").path.getsize(f) > 5]))
def edge_stats(G, tag):
    m = G[G.trees > 1]
    print(tag, "stored %.3g ctl %.3g ratio %.1f | omega/(F-1) all %.2f multi %.2f | mean per group %.2f | w counts %s" % (
        (G.changes + G.ckpt).sum(), G.ctl.sum(), G.ctl.sum() / (G.changes + G.ckpt).sum(),
        G.omega.sum() / (G.cells - 1).clip(lower=0).sum(), m.omega.sum() / (m.cells - 1).clip(lower=0).sum(),
        (m.omega / (m.cells - 1).clip(lower=1)).mean(), G.w.value_counts().to_dict()))
edge_stats(O, "OLD")
G = prep(pd.concat([pd.read_csv(f) for f in glob.glob(f"{W}/results_av_groups/*.csv")]))
edge_stats(G, "NEW")
t = pd.read_csv(f"{W}/tmp/av_all_ensembles.csv")
lg = G.groupby(["dataset", "family", "file"]).agg(log=("log_bytes", "sum"), flat=("flat", "sum")).reset_index()
t = t.merge(lg, on=["dataset", "family", "file"])
print("log==leaf_bytes:", bool((t.log == t.leaf_bytes).all()), "max diff", (t.log - t.leaf_bytes).abs().max())
t["ff"] = t.bytes - t.log + t.flat
m = t.groupby(["dataset", "family"]).agg(ours=("bytes", "sum"), ff=("ff", "sum"), maxdir=("one_group_blocks", lambda s: 4 * s.max()),
       allone=("groups", lambda s: bool((s == 1).all()))).reset_index()
# CellTree memory estimate: 30 bytes per block and tree, the largest ensemble
t["ctmem"] = 30.0 * t.one_group_blocks * 1000
mm = t.groupby(["dataset", "family"]).ctmem.max().reset_index(); m = m.merge(mm, on=["dataset", "family"])
print("TOTAL ours %.2f GB  FF %.1f GB  ratio %.1f" % (m.ours.sum() / 1e9, m.ff.sum() / 1e9, m.ff.sum() / m.ours.sum()))
d = m.groupby("dataset").agg(ours=("ours", "mean"), ff=("ff", "mean"), allone=("allone", "all"), anyone=("allone", "sum")).reindex(ORDER)
d["r"] = d.ff / d.ours
print((d.assign(ours=d.ours / 1e9, ff=d.ff / 1e9)).rename(index=AB).to_string(float_format=lambda x: "%.4g" % x))
m["cat"] = np.where(m.allone, "built", np.where(m.maxdir > 1e12, "dir>1TB", np.where(m.ctmem > 1e12, "30B>1TB", "unclear")))
print(m.cat.value_counts().to_dict())
print(m[m.cat == "unclear"][["dataset", "family", "maxdir", "ctmem"]].to_string())
print("built models:", m[m.cat == "built"].assign(ds=m.dataset.map(AB))[["ds", "family"]].values.tolist())
