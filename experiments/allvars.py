#!/usr/bin/env python3
"""Every variable with parents, not only the ancestors of the outcome: an index of every mechanism of the SCM, so that it
serves any outcome and any intervention.  Phase fit: fit the mechanisms that the main experiment did not fit, with the same
models and rows (fit_scm: at most 50,000 rows, seed 0), and save the extended SCM and the blocks of every new mechanism.
Phase build: index every mechanism with one thread and the default parameters (the indexes of the default run are reused).
No queries are run.  Output: results/allvars/<dataset>_<family>_fit.csv, results/allvars/cache/, and results/allvars_direct/<dataset>_<family>_build.csv
(every mechanism built again, bound alone, into the cache directory with the suffix _direct)."""
import argparse, json, math, pickle, time
from pathlib import Path
import numpy as np, pandas as pd
from common import RESULTS
from counterprovenance.scm import FittedSCM, parents_of, topological, _fit_one
from mech_main import prepare, zoo
# bind_scm compiles a mechanism alone when the treatments are its parents (scm.binding_nodes), so that no mediator is compiled
from mech_proto import MechanismIndex, index_dir

ap = argparse.ArgumentParser(description=__doc__)
for a, kw in (("--data", dict(required=True)), ("--dataset", dict(required=True)), ("--family", dict(required=True)),
              ("--phase", dict(required=True, choices=["fit", "build"])), ("--trees", dict(type=int, default=1000)),
              ("--units", dict(type=int, default=1000)), ("--out", dict(default=""))):
    ap.add_argument(a, **kw)
args = ap.parse_args()
OUT = RESULTS / "allvars"; (OUT / "cache").mkdir(parents=True, exist_ok=True)
ext = OUT / "cache" / f"{args.dataset}_{args.family}.pkl"
state = prepare(args)
if args.phase == "fit":
    d0 = Path(args.data) / args.dataset
    df = pd.read_parquet(d0 / "data.parquet"); df.columns = [str(c) for c in df.columns]
    parents = parents_of(state["edges"])
    for n in df.columns:
        parents.setdefault(n, [])
    if len(df) > 50_000:
        df = df.sample(n=50_000, random_state=0)
    scm = state["scm"]
    todo = [n for n in topological(parents) if parents[n] and n not in scm.models]
    models, rows = dict(scm.models), []
    for n in todo:
        t0 = time.perf_counter()
        models[n] = _fit_one(zoo(args.trees, 1)[args.family], df[parents[n]].to_numpy(dtype=float), df[n].to_numpy(dtype=float))
        rows.append(dict(dataset=args.dataset, family=args.family, node=n, parents=len(parents[n]), fit_s=time.perf_counter() - t0))
    full = FittedSCM(parents, models, dict(scm.ensembles))
    for r in rows:
        ens, k = full.ensembles[r["node"]], r["parents"]
        thr = [set() for _ in range(k)]
        for t in ens.trees:
            fe, th = np.asarray(t.feature), np.asarray(t.threshold)
            for a in range(k):
                thr[a].update(th[fe == a].tolist())
        r.update(trees=len(ens.trees), blocks=float(math.prod(len(s) + 1 for s in thr)))
    tmp = ext.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(dict(state, scm=full))); tmp.replace(ext)
    pd.DataFrame(rows, columns=["dataset", "family", "node", "parents", "fit_s", "trees", "blocks"]).to_csv(OUT / f"{args.dataset}_{args.family}_fit.csv", index=False)
    print(args.dataset, args.family, "fitted", len(rows), "new mechanisms", flush=True)
else:
    full = pickle.loads(ext.read_bytes())["scm"]
    nodes = [n for n in topological(full.parents) if n in full.ensembles]
    from counterprovenance.scm import Infeasible
    t0 = time.perf_counter(); rows = []
    for x in nodes:   # one mechanism at a time, so that one beyond the limits of the index does not stop the others
        try:
            mech = MechanismIndex(full, state["rows"].iloc[0].to_dict(), [x], 2e7, 1, 2e10, 5e7,
                                  cache=str(index_dir(RESULTS, args.dataset, args.family, args.trees, 2e7, 2e10, 5e7)) + "_direct")
            rows += [dict(dataset=args.dataset, family=args.family, status="ok", node=n, **v) for n, v in mech.info.items()]
        except Infeasible as e:
            rows.append(dict(dataset=args.dataset, family=args.family, status=f"infeasible: {str(e)[:80]}", node=x, parents=len(full.parents[x])))
        mech = None
    (RESULTS / "allvars_direct").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "allvars_direct" / f"{args.dataset}_{args.family}_build.csv", index=False)
    print(args.dataset, args.family, len(nodes), "mechanisms,", sum(1 for r in rows if r.get("loaded")), "loaded,",
          sum(1 for r in rows if r["status"] != "ok"), "infeasible,", round(time.perf_counter() - t0, 1), "s", flush=True)
