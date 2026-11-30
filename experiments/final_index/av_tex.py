import glob, math, numpy as np, pandas as pd
W = "/mnt/data/yingli/counterprovenance"
ORDER = "concrete light_tunnel ailerons pol elevators jdk baf mslr postgres census1990 susy methane higgs airline nyc_taxi".split()
AB = dict(zip(ORDER, "CON LT AIL POL ELE JDK BAF MSLR PG CEN SUSY MET HIG AIR NYC".split()))
t = pd.read_csv(f"{W}/tmp/av_all_ensembles.csv")
G = pd.concat([pd.read_csv(f) for f in glob.glob(f"{W}/results_av_groups/*.csv")])
slot_w = np.where(G.trees <= 256, 1, np.where(G.trees <= 65536, 2, 4))
G["w"] = np.round(np.where(G.changes + G.ckpt > 0, (G.log_bytes - G.changes * slot_w) / (G.changes + G.ckpt).clip(lower=1), np.nan)).clip(1, 4)
G["w"] = G.w.fillna(2); G["flat"] = G.cells * G.trees * G.w
t = t.merge(G.groupby(["dataset", "family", "file"]).flat.sum().reset_index(), on=["dataset", "family", "file"])
t["ff"] = t.bytes - t.leaf_bytes + t.flat
grouped = t[t.groups > 1]
print("grouped ensembles", len(grouped), "max final blocks of a grouped ensemble %.3g" % grouped.bfin.max(), "count > 2e7:", int((grouped.bfin > 2e7).sum()))
d = t.groupby("dataset").agg(ens=("file", "count"), groups=("groups", "sum"), one=("one_group_blocks", "sum"), bfin=("bfin", "sum"), cells=("faces", "sum"),
                             gb=("bytes", "sum"), est=("est", "sum"), ff=("ff", "sum")).reindex(ORDER)
for c in ("gb", "est", "ff"): d[c] /= 5e9
def mb(x): return "%.1f\\,GB" % x if x >= 1 else "%d\\,MB" % round(x * 1e3)
def tm(s): return "%d\\,s" % round(s) if s < 60 else ("%.1f\\,min" % (s / 60) if s < 600 else "%d\\,min" % round(s / 60))
bs = t.groupby(["dataset", "family"]).build_s.sum().groupby("dataset").mean().reindex(ORDER)
print("% FIG13 size"); print(" ".join("(%.6g,%d)" % (v, i + 1) for i, v in enumerate(d.gb)))
for i, v in enumerate(d.gb): print("\\node[vlab, anchor=west, xshift=2pt] at (axis cs:%.6g,%d) {%s};" % (v, i + 1, mb(v)))
print("% FIG13 time"); print(" ".join("(%.2f,%d)" % (v, i + 1) for i, v in enumerate(bs)))
for i, v in enumerate(bs): print("\\node[vlab, anchor=west, xshift=2pt] at (axis cs:%.2f,%d) {%s};" % (v, i + 1, tm(v)))
print("% FIG14")
for c in ("one", "bfin", "cells"): print("\\addplot[] coordinates {" + " ".join("(%s,%d)" % (AB[k], round(v)) for k, v in d[c].items()) + "};")
def sci(x):
    e = int(math.floor(math.log10(x))); m = x / 10 ** e
    if round(m, 1) >= 10: m /= 10; e += 1
    return "$%.1f{\\times}10^{%d}$" % (m, e)
print("% TABLE")
for i, (k, r) in enumerate(d.iterrows()):
    print("\\rowcolor{%s} \\pxm{%s} & %s & {:,} & %s & %s & %s \\\\".replace("{:,}", "%s") % ("white" if i % 2 == 0 else "pixelband", AB[k], "{:,}".format(int(r.ens)), "{:,}".format(int(r.groups)), sci(r.one), sci(r.bfin), sci(r.cells)))
print("ALL", "{:,}".format(int(d.ens.sum())), "{:,}".format(int(d.groups.sum())), sci(d.one.sum()), sci(d.bfin.sum()), sci(d.cells.sum()))
print("% APP_SIZE est"); print(" ".join("(%d,%.4g)" % (i + 1, v) for i, v in enumerate(d.est)))
print("% APP_SIZE ours"); print(" ".join("(%d,%.5g)" % (i + 1, v) for i, v in enumerate(d.gb)))
for i, (k, r) in enumerate(d.iterrows()):
    q = r.est / r.gb; lab = ("%.1f" % q if q < 100 else "{:,}".format(int(round(q)))) if q < 1e5 else "1{\\cdot}10^{%d}" % int(math.floor(math.log10(q)))
    if 1e5 <= q: lab = "%d{\\cdot}10^{%d}" % (int(q / 10 ** math.floor(math.log10(q))), int(math.floor(math.log10(q))))
    print("\\node[rotate=90, anchor=west] at (axis cs:%.2f,%.4g) {$\\ge %s\\times$};" % (i + 1 - 0.06, r.est * 1.5, lab))
print("% ABLATION ours"); print(" ".join("(%d,%.4f)" % (i + 1, v) for i, v in enumerate(d.gb)))
print("% ABLATION ff"); print(" ".join("(%d,%.4f)" % (i + 1, v) for i, v in enumerate(d.ff)))
print("ff ratio per dataset", (d.ff / d.gb).rename(index=AB).round(2).to_dict())
print("ratio range text: cells/bfin", (d.bfin / d.cells).rename(index=AB).round(1).to_dict())
print("reduction one/bfin", (d.one / d.bfin).rename(index=AB).map(lambda x: "%.3g" % x).to_dict())
print("est/ours", (d.est / d.gb).rename(index=AB).map(lambda x: "%.3g" % x).to_dict())
print("TOTAL est EB %.1f, BAF dir per model EB %.1f" % (5 * d.est.sum() / 1e9, 4 * d.loc["baf"].one / 5 / 1e18))
