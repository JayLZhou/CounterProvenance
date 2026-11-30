"""Numbers of Exp.3 for the index of every mechanism (results/allvars): per model the size and the one-thread build time,
per dataset their means over the five models, the totals, the break-even against ThreeStep, and, from the cached indexes,
the cells and the blocks of the groups per dataset.  Usage: summarize_av.py [subdir], default allvars."""
import glob, json, os, pickle, sys
import numpy as np, pandas as pd
W = "/mnt/data/yingli/counterprovenance"; SUB = sys.argv[1] if len(sys.argv) > 1 else "allvars"
ORDER = "concrete light_tunnel ailerons pol elevators jdk baf mslr postgres census1990 susy methane higgs airline nyc_taxi".split()
ABBR = dict(zip(ORDER, "CON LT AIL POL ELE JDK BAF MSLR PG CEN SUSY MET HIG AIR NYC".split()))
fs = [f for f in glob.glob(f"{W}/repo_final/results/{SUB}/*_build.csv") if not f.endswith("_RF_build.csv")] + glob.glob(f"{W}/repo_final_lrf/results/{SUB}/*_RF_build.csv")
t = pd.concat([pd.read_csv(f) for f in fs])
t["bfin"] = t.blocks - t.single_blocks + t.two_entries
m = t.groupby(["dataset", "family"]).agg(ens=("node", "count"), bytes=("bytes", "sum"), build_s=("build_s", "sum"), groups_max=("groups", "max"), bfin=("bfin", "sum")).reset_index()
print("models", len(m), "ensembles", int(m.ens.sum()), "total GB %.2f, total build h %.2f" % (m.bytes.sum() / 1e9, m.build_s.sum() / 3600))
big = m.loc[m.bytes.idxmax()]; slow = m.loc[m.build_s.idxmax()]
print("largest model %s %s %.2f GB %.1f min; slowest %s %s %.2f GB %.1f min" % (big.dataset, big.family, big.bytes / 1e9, big.build_s / 60, slow.dataset, slow.family, slow.bytes / 1e9, slow.build_s / 60))
d = m.groupby("dataset").agg(gb=("bytes", "mean"), s=("build_s", "mean"), ens=("ens", "sum"), bfin=("bfin", "sum")).reindex(ORDER)
d["gb"] /= 1e9
print("per dataset mean over five models (GB, s):")
print(" ".join(f"({row.gb:.6g},{i + 1})" for i, row in enumerate(d.itertuples())))
print(" ".join(f"({row.s:.2f},{i + 1})" for i, row in enumerate(d.itertuples())))
print("max dataset size %.2f GB (%s), max dataset time %.1f min (%s)" % (d.gb.max(), d.gb.idxmax(), d.s.max() / 60, d.s.idxmax()))
print("NYC %.0f MB" % (d.loc["nyc_taxi"].gb * 1e3))
print("ensembles per dataset:", {ABBR[k]: int(v) for k, v in d.ens.items()})
print("median groups of the largest ensemble per family:", m.groupby("family").groups_max.median().to_dict())
# break-even against ThreeStep: build / (ThreeStep - CellForest) per query, query times of the main experiment
def mean_us(pats, col):
    out = {}
    for p in pats:
        for f in glob.glob(p):
            x = pd.read_csv(f); out.setdefault((x.dataset[0], x.family[0]), []).append(float(x[col].iloc[0]))
    return {k: np.mean(v) for k, v in out.items()}
tw = mean_us([f"{W}/repo_final/results/main/*_d*_twin.csv", f"{W}/repo_final_lrf/results/main/*_RF_d*_twin.csv"], "full_us")
tw = {k: v for k, v in tw.items() if k[1] != "RF" or True}
th = mean_us([f"{W}/repo_dev2/results/main/*_d*_three_step.csv"], "mean_us"); th = {k: v for k, v in th.items() if k[1] != "RF"}
th.update(mean_us([f"{W}/repo_lrf/results/main/*_RF_d*_three_step.csv"], "mean_us"))
be = sorted((row.build_s / ((th[k] - tw[k]) * 1e-6), k) for row in m.itertuples() for k in [(row.dataset, row.family)] if k in tw and k in th)
print("break-even: %d models, median %.0f queries, max %.0f %s" % (len(be), be[len(be) // 2][0], be[-1][0], be[-1][1]))
json.dump(dict(models=m.to_dict("records")), open(f"{W}/tmp/summary_{SUB}.json", "w"), default=float)
