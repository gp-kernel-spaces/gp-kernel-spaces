import json
import glob
import numpy as np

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
F = ["CR", "CRs", "F2", "HH"]
A = {c: [json.load(open(f)) for f in sorted(glob.glob("robust/A_%s_%d_*.json" % c))] for c in N}
B = {c: [json.load(open(f)) for f in sorted(glob.glob("robust/B_%s_%d_*.json" % c))] for c in N}
print("A runs", sum(map(len, A.values())), "B runs", sum(map(len, B.values())))
m = lambda D, h: float(np.mean([np.mean([h(r) for r in d]) for d in D.values() if d]))
for w in ("first", "best"):
    print("\n", w, "start")
    for k in F:
        print(
            k,
            "worse than unrelated:",
            {
                p: round(100 * m(A, lambda r: r[f"{k}|{p}"][w][1] > r["I"][1]))
                for p in ("ml", "eta", "ridge")
                if f"{k}|{p}" in A[N[0]][0]
            },
            "eta beats ML",
            round(m(A, lambda r: r[k + "|eta"][w][1] < r[k + "|ml"][w][1]), 2),
        )
    print(
        "pooled eta vs ML NLPD",
        round(np.mean([m(A, lambda r: r[k + "|eta"][w][1] < r[k + "|ml"][w][1]) for k in F]), 3),
        "RRMSE",
        round(np.mean([m(A, lambda r: r[k + "|eta"][w][0] < r[k + "|ml"][w][0]) for k in F]), 3),
    )
    print(
        "HH ML median NLPD",
        {
            c[0] + str(c[1]): round(float(np.median([r["HH|ml"][w][1] for r in A[c]])), 1)
            for c in N
            if A[c]
        },
    )
print(
    "objective gain >0.1 by restarts",
    {
        k + p: round(m(A, lambda r: r[f"{k}|{p}"]["gain"] > 0.1), 2)
        for k in F
        for p in ("ml", "eta", "ridge")
        if f"{k}|{p}" in A[N[0]][0]
    },
)
rng = np.random.default_rng(0)
G = ["CRs", "F2", "HH"]
for i, t in ((1, "NLPD"), (0, "RRMSE")):
    W = [
        np.array([np.mean([r[k + "|eta|sel"][i] < r[k + "|ridge|sel"][i] for k in G]) for r in d])
        for d in B.values()
        if d
    ]
    s = [np.mean([w[rng.integers(0, len(w), len(w))].mean() for w in W]) for _ in range(2000)]
    print(
        "wide grid, tuned matrix vs tuned ridge",
        t,
        round(np.mean([w.mean() for w in W]), 3),
        np.percentile(s, [2.5, 97.5]).round(3),
        {k: round(m(B, lambda r: r[k + "|eta|sel"][i] < r[k + "|ridge|sel"][i]), 2) for k in G},
    )
I = {c: {s: json.load(open("bench/%s_%d_%d.json" % (*c, s)))["I"] for s in range(10)} for c in N}
for k in F + ["mean"]:
    for p in ("eta", "ridge"):
        if f"{k}|{p}|sel" in B[N[0]][0]:
            print(
                k,
                p,
                "worse than unrelated %",
                round(
                    100
                    * np.mean(
                        [
                            np.mean([r[f"{k}|{p}|sel"][1] > I[c][s][1] for s, r in enumerate(d)])
                            for c, d in B.items()
                            if d
                        ]
                    )
                ),
                "strengths",
                np.unique(
                    [r[f"{k}|{p}|sel"][2] for d in B.values() for r in d], return_counts=True
                ),
            )
