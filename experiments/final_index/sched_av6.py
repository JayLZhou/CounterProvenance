"""Every mechanism of every model (allvars.py): phase fit for all 75 models (up to FIT_JOBS at once), then, once the build of
the ancestors (sched_all.py) is done, phase build with the builds running at once within BUDGET GB by an estimate (30 bytes
per block and tree of a new mechanism that is one group, 200 GB for a model with a new mechanism that is grouped, else the
peak of the paper's run); a failed build is retried alone at the end."""
import glob, os, subprocess, time
import pandas as pd
W = "/mnt/data/yingli/counterprovenance"; L = W + "/logs/allvars_direct"; BUDGET = 900.0; FIT_JOBS = 16
os.makedirs(L, exist_ok=True)
fs = [f for f in glob.glob(W + '/repo_lean/results/rss/*.csv') if not f.endswith('_RF.csv')] + glob.glob(W + '/repo_lrf/results/rss/*_RF.csv')
r = pd.concat([pd.read_csv(f) for f in fs])
a = pd.read_csv(W + "/tmp/all_ensembles.csv")
models = sorted({(d, f) for d, f in zip(a.ds, a.fam)})
def repo(fam): return "repo_final_lrf" if fam == "RF" else "repo_final"
def res(ds, fam, kind): return f"{W}/{repo(fam)}/results/{'allvars' if kind == 'fit' else 'allvars_direct'}/{ds}_{fam}_{kind}.csv"
def start(ds, fam, phase):
    R = repo(fam)
    env = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", TMPDIR=W + "/tmp", CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{W}/{R}:{W}/chirho_pkgs", CF_START_CAP="1024")
    log = open(f"{L}/{phase}_{ds}_{fam}.log", "a")
    cmd = ["timeout", "28800", W + "/env/bin/python", "allvars.py", "--data", W + "/data/causal", "--dataset", ds, "--family", fam, "--phase", phase]
    return subprocess.Popen(cmd, cwd=f"{W}/{R}/experiments", env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
def say(*x):
    with open(L + "/progress.txt", "a") as f: print(time.strftime("%F %T"), *x, file=f, flush=True)
# build only: a model is built as soon as its fit is there (the fits run in sched_av.py, which was stopped after its fits started)
def others():
    out = subprocess.run(["pgrep", "-f", "allvars.py --data .* --phase build"], capture_output=True, text=True).stdout.split()
    return [x for x in out]
def scope_mem():
    tot = 0
    for u in ("cf-allvars6.scope",):
        v = subprocess.run(["systemctl", "--user", "show", u, "-p", "MemoryCurrent", "--value"], capture_output=True, text=True).stdout.strip()
        tot += int(v) if v.isdigit() else 0
    return tot / 1e9
def alive(ds, fam):
    return subprocess.run(["pgrep", "-f", f"allvars.py --data .* --dataset {ds} --family {fam} --phase build"], capture_output=True).returncode == 0
def est(ds, fam):
    g = r[(r.dataset == ds) & (r.family == fam)]
    n = pd.read_csv(res(ds, fam, "fit")) if os.path.exists(res(ds, fam, "fit")) else pd.DataFrame(columns=["blocks", "trees"])
    pairs = n.blocks * n.trees
    one = pairs[(n.blocks <= 5e7) & (pairs <= 2e10)]
    grouped = bool(((n.blocks > 5e7) | (pairs > 2e10)).any())
    base = max(float(one.max()) * 30e-9 if len(one) else 0.0, 20.0 if grouped else 0.0, min(float(g.peak.max()) / 1e9 if len(g) else 50.0, 400.0))
    return base * 1.2 + 10
tried = set()
for attempt in (1, 2):
    if attempt == 2: tried = set()
    running = {}; idle = 0
    while True:
        jobs = sorted([k for k in models if os.path.exists(res(*k, "fit"))], key=lambda k: est(*k))
        pending = [k for k in jobs if not os.path.exists(res(*k, "build")) and k not in running and k not in tried and not alive(*k)]
        if not pending and not running and len(jobs) == len(models): break
        idle = idle + 1 if (not pending and not running) else 0
        if idle > 360: say('a fit never arrived, stopping'); break   # two hours with nothing to do
        for k, p in list(running.items()):
            if p.poll() is not None:
                say("build", *k, "exit=%s" % p.returncode, "done=%s" % os.path.exists(res(*k, "build")), "est=%.0fGB" % est(*k)); del running[k]
        used = sum(est(*k) for k in running)
        for k in list(pending):
            if not running or (attempt == 1 and scope_mem() < 900 and len(others()) < 28):
                running[k] = start(*k, "build"); tried.add(k); pending.remove(k); used += est(*k); say("start build", *k, "est=%.0fGB" % est(*k), "attempt", attempt)
                if attempt == 2: break
        time.sleep(20)
say("BUILD missing:", [k for k in jobs if not os.path.exists(res(*k, "build"))])
with open(L + "/done.txt", "a") as f: print("ALLVARS_DONE", file=f)
