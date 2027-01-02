import json
import glob
import numpy as np

rng = np.random.default_rng(0)
S = ["CR", "CRs", "F2", "HH", "mean"]


def ci(D):
    b = D[rng.integers(0, len(D), (5000, len(D)))].mean(1)
    return "%+.3f [%+.3f,%+.3f]" % (D.mean(), *np.percentile(b, [2.5, 97.5]))


P = {}
for k in ("positive", "signed", "groups"):
    for n in (18, 36):
        R = [
            x for f in sorted(glob.glob(f"results/main_{k}_{n}_*.json")) for x in json.load(open(f))
        ]
        g = lambda m, i: np.array([r[m][i] for r in R])
        print(
            f"\n== {k} n={n} ({len(R)}) true {g('true',0).mean():.3f}/{g('true',1).mean():.2f} none {g('none',0).mean():.3f}/{g('none',1).mean():.2f}"
        )
        for e in ("1", "1.5", "2", "3", "5"):
            print(
                f"  eta={e:3} ",
                " ".join(f"{m} {g(m+'|'+e,0).mean():.3f}/{g(m+'|'+e,1).mean():.2f}" for m in S),
            )
        for m in S:
            print(
                f"  eta2-eta1 {m:4} RMSE",
                ci(g(m + "|2", 0) - g(m + "|1", 0)),
                "NLPD",
                ci(g(m + "|2", 1) - g(m + "|1", 1)),
            )
        for m in S[:4]:
            print(
                f"  mean-{m} at eta2 RMSE",
                ci(g("mean|2", 0) - g(m + "|2", 0)),
                "NLPD",
                ci(g("mean|2", 1) - g(m + "|2", 1)),
            )
        print(
            "  mean|2 - none  RMSE",
            ci(g("mean|2", 0) - g("none", 0)),
            "NLPD",
            ci(g("mean|2", 1) - g("none", 1)),
        )
