import glob, json, numpy as np, pandas as pd
W = "/mnt/data/yingli/counterprovenance"
ORDER = "concrete light_tunnel ailerons pol elevators jdk baf mslr postgres census1990 susy methane higgs airline nyc_taxi".split()
AB = dict(zip(ORDER, "CON LT AIL POL ELE JDK BAF MSLR PG CEN SUSY MET HIG AIR NYC".split()))
fs = [f for f in glob.glob(f"{W}/repo_final/results/allvars_direct/*_build.csv") if not f.endswith("_RF_build.csv")] + glob.glob(f"{W}/repo_final_lrf/results/allvars_direct/*_RF_build.csv")
b = pd.concat([pd.read_csv(f) for f in fs]); b["file"] = b.node.astype(str).str.replace("/", "_").str.replace(" ", "_")
p = pd.concat([pd.read_csv(f) for f in glob.glob(f"{W}/results_av_parts/*.csv")])
t = b.merge(p, on=["dataset", "family", "file"], how="outer", indicator=True)
print("merge:", t._merge.value_counts().to_dict(), "groups==ngroups:", bool((t.groups == t.ngroups).all()), "packed==bytes_one_level:", bool((t.packed == t.bytes_one_level).all()))
t["bfin"] = t.blocks - t.single_blocks + t.two_entries
t["cellpart"] = 16 * t.faces + t.leaf_bytes
t["est"] = 4 * t.one_group_blocks + t.ct_leaves
print("TOTAL GB %.2f; cells+leaves %.2f GB (%.3f), values %.2f, leaves %.2f; rest %.2f" % (t.bytes.sum()/1e9, t.cellpart.sum()/1e9, t.cellpart.sum()/t.bytes.sum(), 16*t.faces.sum()/1e9, t.leaf_bytes.sum()/1e9, (t.bytes-t.cellpart).sum()/1e9))
d = t.groupby("dataset").agg(ens=("file", "count"), groups=("groups", "sum"), one=("one_group_blocks", "sum"), bfin=("bfin", "sum"), cells=("faces", "sum"), gb=("bytes", "sum"), est=("est", "sum")).reindex(ORDER)
d["gb"] /= 5e9; d["est"] /= 5e9
d["red"] = d.one / d.bfin; d["cb"] = d.bfin / d.cells
d["allone"] = d.ens == d.groups
pd.set_option("display.width", 250)
print(d.rename(index=AB).to_string(float_format=lambda x: "%.4g" % x))
print("ALL ens %d groups %d one %.3g bfin %.3g cells %.3g" % (d.ens.sum(), d.groups.sum(), d.one.sum(), d.bfin.sum(), d.cells.sum()))
print("est total PB %.1f (sum over models), measured GB %.2f" % (5*d.est.sum()/1e6, 5*d.gb.sum()))
# one group per model in ELE, BAF, CEN: per-ensemble one-group check
one = t[t.groups == 1].groupby("dataset").size(); print("ensembles with one group per dataset:", one.rename(index=AB).to_dict())
# CellTable lower bound per model on CON: block directory alone
m = t.groupby(["dataset", "family"]).agg(one=("one_group_blocks", "sum"), ctl=("ct_leaves", "sum"), gb=("bytes", "sum")).reset_index()
m["dir"] = 4 * m.one; m["ds"] = m.dataset.map(AB)
print("CON block dir PB per model mean %.1f" % (m[m.ds=="CON"].dir.mean()/1e15))
print("per dataset: share of blocks in estimate", (m.groupby("ds").dir.sum() / (m.groupby("ds").dir.sum() + m.groupby("ds").ctl.sum())).round(3).to_dict())
print("MET per model: leaves GB %.2f, blocks GB %.2f" % (m[m.ds=="MET"].ctl.mean()/1e9, m[m.ds=="MET"].dir.mean()/1e9))
t.to_csv(f"{W}/tmp/av_all_ensembles.csv", index=False)
