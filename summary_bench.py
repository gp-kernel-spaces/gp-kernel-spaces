import json
import glob
import numpy as np
import sys

N = [
    ("f1", 3),
    ("f1", 6),
    ("f2", 3),
    ("f2", 6),
    ("beam", 3),
    ("beam", 6),
    ("borehole", 3),
    ("borehole", 6),
    ("piston", 3),
    ("piston", 6),
    ("cars", 3),
    ("cars", 6),
    ("servo", 3),
]
K = ["CR", "CRs", "F2", "HH", "mean"]
out = {}
D = {c: [json.load(open(f)) for f in sorted(glob.glob("bench/%s_%d_*.json" % c))] for c in N}
D = {c: d for c, d in D.items() if d}
g = lambda c, m, i: np.array([r[m][i] for r in D[c]])
med = lambda c, m, i: float(np.median(g(c, m, i)))
for i, t in ((1, "NLPD"), (0, "RRMSE")):
    print("\n####", t, "medians")
    M = ["I"] + [
        f"{k}|{p}"
        for k in K
        for p in ("ml|0", "eta|2", "eta|sel", "ridge|2", "ridge|sel")
        if (k, p[:5]) != ("CR", "ridge")
    ]
    for c in D:
        print(
            c,
            len(D[c]),
            " ".join(f"{m.replace('|sel','*').replace('|0','')}:{med(c, m, i):.2f}" for m in M),
        )


def cmp(a, b, i):
    """share of replications where a beats b, number of configurations (of len(D)) where the median paired difference favours a, with sign test counts"""
    w = [float((g(c, a, i) < g(c, b, i)).mean()) for c in D]
    d = [float(np.median(g(c, a, i) - g(c, b, i))) for c in D]
    return (
        f"wins {np.mean(w):.2f} | configs {sum(x < 0 for x in d)}/{len(d)} | median diffs "
        + " ".join(f"{x:+.2f}" for x in d)
    )


print("\n(1) eta=2 vs ML")
[print(k, t, cmp(f"{k}|eta|2", f"{k}|ml|0", i)) for k in K for i, t in ((1, "NLPD"), (0, "RRMSE"))]
print("\n(2) selected matrix vs selected ridge")
[
    print(k, t, cmp(f"{k}|eta|sel", f"{k}|ridge|sel", i))
    for k in K[1:]
    for i, t in ((1, "NLPD"), (0, "RRMSE"))
]
print("\n(2b) eta=2 fixed vs selected ridge")
[
    print(k, t, cmp(f"{k}|eta|2", f"{k}|ridge|sel", i))
    for k in K[1:]
    for i, t in ((1, "NLPD"), (0, "RRMSE"))
]
print("\n(3) averages vs families")
[
    print(p, k, t, cmp(f"mean|{p}", f"{k}|{p}", i))
    for p in ("ml|0", "eta|2", "eta|sel", "ridge|sel")
    for k in K[1:4]
    for i, t in ((1, "NLPD"), (0, "RRMSE"))
]
print("\nmean eta2 vs independent", cmp("mean|eta|2", "I", 1), cmp("mean|eta|2", "I", 0))
print("\nselected strengths")
[
    print(k, p, np.unique(np.concatenate([g(c, f"{k}|{p}|sel", 2) for c in D]), return_counts=True))
    for k in K[1:]
    for p in ("eta", "ridge")
]
print("\nbad predictions: share of replications with NLPD > that of R=I")
[
    print(
        m,
        np.round([float((g(c, m, 1) > g(c, "I", 1)).mean()) for c in D], 2),
        round(float(np.mean([(g(c, m, 1) > g(c, "I", 1)).mean() for c in D])), 2),
    )
    for k in K
    for m in [
        f"{k}|{p}"
        for p in ("ml|0", "eta|2", "eta|sel", "ridge|2", "ridge|sel")
        if (k, p[:5]) != ("CR", "ridge")
    ]
]
print("\n(4) preset vs preset, added after reading the results")
[
    print(k, t, cmp(f"{k}|eta|2", f"{k}|ridge|2", i))
    for k in K[1:]
    for i, t in ((1, "NLPD"), (0, "RRMSE"))
]
rng = np.random.default_rng(0)


def boot(a, b, i, ks):
    """mean over configurations and families of the share of runs where a wins; 95% interval, replications resampled within configurations (families kept together)"""
    W = [np.mean([(g(c, f"{k}|{a}", i) < g(c, f"{k}|{b}", i)) for k in ks], 0) for c in D]
    s = [np.mean([w[rng.integers(0, len(w), len(w))].mean() for w in W]) for _ in range(2000)]
    return "%.2f [%.2f, %.2f]" % (np.mean([w.mean() for w in W]), *np.percentile(s, [2.5, 97.5]))


print("\nshare of wins, families pooled")
F = K[1:4]
for a, b, ks in (
    ("eta|2", "ml|0", K[:4]),
    ("eta|sel", "ml|0", K[:4]),
    ("ridge|sel", "ml|0", F),
    ("eta|sel", "ridge|sel", F),
    ("eta|2", "ridge|sel", F),
    ("eta|2", "ridge|2", F),
):
    print(a, b, "NLPD", boot(a, b, 1, ks), "RRMSE", boot(a, b, 0, ks))
print("\nby points per level: share of wins eta=2 vs ML, NLPD")
[
    print(
        p,
        k,
        round(
            float(
                np.mean(
                    [(g(c, k + "|eta|2", 1) < g(c, k + "|ml|0", 1)).mean() for c in D if c[1] == p]
                )
            ),
            2,
        ),
    )
    for p in (3, 6)
    for k in K[:4]
]

print("\n(1b) preset matrix penalty against preset ridge (share of better densities)")
import glob as _g, json as _j
_r = [_j.load(open(f)) for f in _g.glob("bench/*.json")]
for _k in ("CRs", "F2", "HH"):
    print(_k, "%.0f%% of %d" % (100 * np.mean([o[f"{_k}|eta|2"][1] < o[f"{_k}|ridge|2"][1] for o in _r]), len(_r)))
