"""Coverage and smallest eigenvalue for HH with six starting points, as in robust.py (A), splits 0-9.
coverage_six.csv holds the results of a separate run with bench.py. This script recomputes one data set and prints it next to the saved values.
Usage: coverage_six.py problem points seed"""

import csv
import sys
import numpy as np
import robust as r
import coverage as cv

if __name__ == "__main__":
    name, per, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    X, c, y, Xt, ct, yt, L = r.b.data(name, int(per), seed)
    r.OBJ[1] = X.shape[1] + 1
    saved = [l for l in csv.DictReader(open("coverage_six.csv")) if (l["problem"], l["points"], l["split"]) == (name, per, str(seed))]
    for pen, e in (("none", 1), ("eta2", 2)):
        R = []
        for s in range(6):
            r.START[0] = None if s == 0 else np.random.default_rng([seed, s, 5])
            f = r.b.fit(X, c, y, L, "HH", np.random.default_rng([seed, 7]), eta=e, lam=0)
            q = cv.sc(f, X, c, Xt, ct, yt)
            R.append((float(r.OBJ[0]), q[0], q[3], float(r.b.score(f, X, c, Xt, ct, yt)[0])))
        for lab, v in (("one", R[0]), ("best of six", min(R, key=lambda t: t[0]))):
            l = [l for l in saved if (l["penalty"], l["start"]) == (pen, lab)][0]
            print(name, per, seed, pen, lab, "recomputed %.3f %.1e %.4f" % v[1:], "saved %.3f %.1e %.4f" % (float(l["coverage95"]), float(l["smallest_eigenvalue"]), float(l["rrmse"])))
