"""Rebuild mechanisms with scm.binding_nodes (no monkeypatch) and compare with the _direct cache, recursively, ignoring timing fields."""
import pickle, sys, time
import numpy as np
W = "/mnt/data/yingli/counterprovenance"; R = sys.argv[1]; ds, fam = sys.argv[2], sys.argv[3]; nodes = sys.argv[4:]
sys.path.insert(0, f"{W}/{R}"); sys.path.insert(0, f"{W}/{R}/experiments")
from counterprovenance.scm import bind_scm
from counterprovenance.index import ProvenanceIndex
TIMING = ("second", "time", "_s")
def eq(a, b, path, out, depth=0):
    if len(out) > 5 or depth > 12: return
    if type(a) is not type(b): out.append((path, "type", type(a).__name__, type(b).__name__)); return
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True): out.append((path, "array"))
        return
    if isinstance(a, memoryview): a, b = np.asarray(a), np.asarray(b); return eq(a, b, path, out, depth)
    if isinstance(a, dict):
        if set(a) != set(b): out.append((path, "keys")); return
        for k in a:
            if isinstance(k, str) and ("second" in k or (any(t in k for t in TIMING) and isinstance(a[k], float))): continue
            eq(a[k], b[k], f"{path}[{k!r}]", out, depth + 1)
        return
    if isinstance(a, (list, tuple)):
        if len(a) != len(b): out.append((path, "len")); return
        for i, (x, y) in enumerate(zip(a, b)): eq(x, y, f"{path}[{i}]", out, depth + 1)
        return
    st = None
    try:
        st = (a.__getstate__(), b.__getstate__())
    except Exception:
        pass
    if st is not None and st[0] is not None and not isinstance(a, (int, float, str, bytes, bool)):
        sa, sb = st
        if isinstance(sa, tuple) and len(sa) == 2 and sa[0] is None: sa, sb = sa[1], sb[1]
        return eq(sa, sb, path, out, depth + 1)
    if a != a and b != b: return
    if a != b: out.append((path, repr(a)[:40], repr(b)[:40]))
scm = pickle.load(open(f"{W}/{R}/results/allvars/cache/{ds}_{fam}.pkl", "rb"))
unit0 = scm["rows"].iloc[0].to_dict(); scm = scm["scm"]
for x in nodes:
    t0 = time.perf_counter()
    b = bind_scm(scm, unit0, list(scm.parents[x]), x, threads=1, native=True)
    idx = ProvenanceIndex(b, grouping="tables", budget=int(2e7), build_threads=1, one_pairs=2e10, one_max=50_000_000)
    s = time.perf_counter() - t0
    old, info = pickle.load(open(f"{W}/{R}/results/indexes/{ds}_{fam}_t1000_b2e+07_p2e+10_m50000000_s1024_direct/{x}.pkl", "rb"))
    new = pickle.loads(pickle.dumps(idx, protocol=5)); out = []
    eq(new, old, "index", out)
    print(ds, fam, x, "build %.1f s (direct run %.1f s)" % (s, info["build_s"]), "identical except timings:" , not out, out[:5], flush=True)
