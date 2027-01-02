import json
import glob
import os
import numpy as np

D = {}
for f in sorted(glob.glob("coverage/*.json")):
    D.setdefault(tuple(os.path.basename(f)[:-5].split("_")[:2]), []).append(json.load(open(f)))
print({c: len(d) for c, d in D.items()})
rng = np.random.default_rng(0)


def ci(W):
    s = [np.mean([w[rng.integers(0, len(w), len(w))].mean() for w in W]) for _ in range(2000)]
    return "%.3f [%.3f, %.3f]" % (np.mean([w.mean() for w in W]), *np.percentile(s, [2.5, 97.5]))


M = list(next(iter(D.values()))[0])
d = [abs(r[m][1] - r[m][4]) for v in D.values() for r in v for m in M if m != "I"]
print("reproduced NLPD: share |diff|<1e-6: %.4f, max %.2g" % (np.mean(np.array(d) < 1e-6), max(d)))
for m in M:
    print(
        m.ljust(14),
        "coverage",
        ci([np.array([r[m][0] for r in v]) for v in D.values()]),
        "| 3 per level %.2f, 6: %.2f"
        % tuple(
            np.mean([np.mean([r[m][0] for r in v]) for c, v in D.items() if c[1] == p])
            for p in "36"
        ),
        "| noise at bound %.2f"
        % np.mean([np.mean([r[m][2] < 1.01e-6 for r in v]) for v in D.values()]),
        "| min eig<1e-6: %.2f"
        % np.mean([np.mean([r[m][3] < 1e-6 for r in v]) for v in D.values()]),
    )
for k in ("CR", "CRs", "F2", "HH"):
    print(
        k,
        "preset - ML",
        ci([np.array([r[f"{k}|eta|2"][0] - r[f"{k}|ml|0"][0] for r in v]) for v in D.values()]),
    )
