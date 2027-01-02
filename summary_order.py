"""Effect of the order of the categories (see order.py)."""

import glob
import json
import os

import numpy as np

D = {}
for f in sorted(glob.glob("order/*.json")):
    D.setdefault("_".join(os.path.basename(f).split("_")[:2]), []).append(json.load(open(f)))
print(len(D), "cases,", sum(map(len, D.values())), "data sets")
rng = np.random.default_rng(0)
per_split = lambda v, m, i: np.array([np.mean(r[m][i]) for r in v])
M = list(next(iter(D.values()))[0])
for m in M:
    a = np.array([np.median(per_split(v, m, 0)) for v in D.values()])
    b = np.array([np.median(per_split(v, m, 1)) for v in D.values()])
    share = np.mean([np.mean(per_split(v, m, 0) > 0.1) for v in D.values()])
    print(f"{m:15s} mean prediction: median over cases {np.median(a):.3g}, range [{a.min():.2g}, {a.max():.2g}]"
          f" | share of data sets above 0.1 sd: {share:.2f} | NLPD: median {np.median(b):.3g}")
for it in (150, 1000):
    w = [(per_split(v, f"HH|eta|{it}", 0) < per_split(v, f"HH|ridge|{it}", 0)) for v in D.values()]
    s = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in w]) for _ in range(2000)]
    print(it, "matrix penalty less sensitive than ridge: %.2f [%.2f, %.2f]" % (np.mean([x.mean() for x in w]), *np.percentile(s, [2.5, 97.5])),
          "| cases", sum(np.median(per_split(v, f"HH|eta|{it}", 0)) < np.median(per_split(v, f"HH|ridge|{it}", 0)) for v in D.values()), "of", len(D))
