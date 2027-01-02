"""Effect of the order of the categories for the coordinates of Archakov and Hansen (see order_ah.py), next to order.py."""

import glob
import json
import os

import numpy as np


def load(d):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(d + "/*.json"))}


A, H = load("order_ah"), load("order")
assert set(A) == set(H), "the two studies must use the same data sets"
cases = sorted({k.rsplit("_", 1)[0] for k in A})
print(len(cases), "cases,", len(A), "data sets")
for it in (150, 1000):
    for D, m in ((H, "HH|ml"), (A, "AH|ml"), (H, "HH|ridge"), (A, "AH|ridge"), (H, "HH|eta"), (A, "AH|eta")):
        v = {c: np.array([np.mean(D[k][f"{m}|{it}"][0]) for k in D if k.rsplit("_", 1)[0] == c]) for c in cases}
        med = [np.median(x) for x in v.values()]
        print(f"{it:5d} {m:9s} median over cases {np.median(med):.2g}, range [{min(med):.1g}, {max(med):.2g}],"
              f" above 0.1 sd: {np.mean(np.concatenate(list(v.values())) > 0.1):.0%}, largest {max(x.max() for x in v.values()):.2g}")
for it in (150, 1000):
    for m in ("AH|ml", "AH|eta", "AH|ridge"):
        worse = np.mean([A[k][f"{m}|{it}"][2][1] > A[k]["I"][1] for k in A])
        print(f"{it:5d} {m:9s} density worse than unrelated categories: {worse:.0%} of {len(A)} data sets")
