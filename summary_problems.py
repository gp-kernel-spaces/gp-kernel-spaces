"""Share of runs in which the matrix penalty is better, by problem, with the same weight for each of the seven problems (Section 4)."""
import glob
import json
import os
import numpy as np

P = ["f1", "f2", "beam", "borehole", "piston", "cars", "servo"]
D = {}
for f in glob.glob("bench/*.json"):
    p, n, _ = os.path.basename(f)[:-5].split("_")
    D.setdefault((p, int(n)), []).append(json.load(open(f)))
rng = np.random.default_rng(0)
for t, a, b, i, K in (
    ("preset penalty vs none, density", "eta|2", "ml|0", 1, ["CR", "CRs", "F2", "HH"]),
    ("preset penalty vs none, error", "eta|2", "ml|0", 0, ["CR", "CRs", "F2", "HH"]),
    ("tuned matrices vs tuned parameters, density", "eta|sel", "ridge|sel", 1, ["CRs", "F2", "HH"]),
    ("tuned matrices vs tuned parameters, error", "eta|sel", "ridge|sel", 0, ["CRs", "F2", "HH"]),
):
    v = np.array([np.mean([np.mean([r[f"{k}|{a}"][i] < r[f"{k}|{b}"][i] for r in D[c]]) for c in D if c[0] == p for k in K]) for p in P])
    boot = np.percentile(v[rng.integers(0, 7, (100000, 7))].mean(1), [2.5, 97.5])
    print(t, dict(zip(P, v.round(2).tolist())), "| mean %.3f, bootstrap over problems [%.3f, %.3f]" % (v.mean(), *boot))
