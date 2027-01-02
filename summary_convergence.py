"""Fits with at most 150 and 3000 iterations (convergence.csv, splits 0-5, written by a separate run of convergence.py)."""
import csv
import numpy as np

R = {(r["problem"], r["points"], r["split"], r["kernel"], r["penalty"], r["max_iterations"]): r for r in csv.DictReader(open("convergence.csv"))}
S = sorted({k[:3] for k in R})
v = lambda r, c: float(r[c])
for it in ("150", "3000"):
    print("at most", it, "iterations,", len(S), "data sets")
    for k in ("CR", "CRs", "F2", "HH"):
        for p in ("none", "eta2", "ridge2"):
            q = [R[s + (k, p, it)] for s in S if s + (k, p, it) in R]
            if q:
                print("  %-4s%-7s not converged %3.0f%%, worse than unrelated %3.0f%%, coverage %.2f, smallest eigenvalue < 1e-6 %3.0f%%" % (k, p, *(100 * np.mean(x) for x in ([r["converged"] != "True" for r in q], [v(r, "nlpd") > v(r, "nlpd_unrelated") for r in q])), np.mean([v(r, "coverage95") for r in q]), 100 * np.mean([v(r, "smallest_eigenvalue") < 1e-6 for r in q])))
    for n in ("3", "6", "36"):
        w = [v(R[s + (k, "eta2", it)], "nlpd") < v(R[s + (k, "none", it)], "nlpd") for s in S if s[1] in n for k in ("CR", "CRs", "F2", "HH")]
        print("  matrix penalty better than none, points per category", " and ".join(n), ": %.1f%% of %d" % (100 * np.mean(w), len(w)))
    print("  servo, HH, eta=2: median NLPD %.0f" % np.median([v(R[s + ("HH", "eta2", it)], "nlpd") for s in S if s[0] == "servo"]))
