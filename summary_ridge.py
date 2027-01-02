import json
import glob
import numpy as np

rng = np.random.default_rng(0)


def ci(D):
    b = D[rng.integers(0, len(D), (5000, len(D)))].mean(1)
    return "%+.3f [%+.3f,%+.3f]" % (D.mean(), *np.percentile(b, [2.5, 97.5]))


L = lambda t, k, n: [
    x
    for f in sorted(
        glob.glob(f"results/{t}_{k}_{n}_*.json"), key=lambda f: int(f.split("_")[-1][:-5])
    )
    for x in json.load(open(f))
]
for k in ("positive", "signed", "groups"):
    for n in (18, 36):
        A, R = L("main", k, n), L("ridge", k, n)
        assert all(abs(a["true"][0] - r["true"][0]) < 1e-12 for a, r in zip(A, R))
        g = lambda D, m, i: np.array([d[m][i] for d in D])
        print(f"== {k} {n} none {g(A,'none',0).mean():.3f}/{g(A,'none',1).mean():.3f}")
        for m in ("CRs", "F2", "HH"):
            print(
                f"  {m:4} ridge",
                *(
                    f"{l}: {g(R,m+'|'+l,0).mean():.3f}/{g(R,m+'|'+l,1).mean():.3f}"
                    for l in ("0.5", "1", "2", "4")
                ),
                "| matrix eta2",
                f"{g(A,m+'|2',0).mean():.3f}/{g(A,m+'|2',1).mean():.3f}",
                "| matrix-ridge2 RMSE",
                ci(g(A, m + "|2", 0) - g(R, m + "|2", 0)),
                "NLPD",
                ci(g(A, m + "|2", 1) - g(R, m + "|2", 1)),
            )
