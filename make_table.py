"""LaTeX table of medians (NLPD) for the appendix, and the share of runs worse than independent levels for the main text."""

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
D = {c: [json.load(open(f)) for f in sorted(glob.glob("bench/%s_%d_*.json" % c))] for c in N}


def cell(x):
    return "$%.2f$" % x if abs(x) < 100 else "$%.0f$" % x


def tab(i):
    L = []
    for c in N:
        m = lambda k: float(np.median([r[k][i] for r in D[c]]))
        L.append(
            f"{c[0]}, {c[1]} & "
            + " & ".join(
                [cell(m("I"))]
                + [
                    cell(m(k + p))
                    for k in ("CR", "F2", "HH")
                    for p in ("|ml|0", "|eta|2", "|eta|sel", "|ridge|sel")
                    if not (k == "CR" and "ridge" in p)
                ]
            )
            + r" \\"
        )
    return "\n".join(L)


open("tab_nlpd.tex", "w").write(tab(1))
open("tab_rrmse.tex", "w").write(tab(0))
for k in ("CR", "CRs", "F2", "HH", "mean"):
    print(
        k,
        [
            (
                "%.0f"
                % (100 * np.mean([np.mean([r[k + p][1] > r["I"][1] for r in D[c]]) for c in N]))
                if k + p in D[N[0]][0]
                else "-"
            )
            for p in ("|ml|0", "|eta|2", "|eta|sel", "|ridge|2", "|ridge|sel")
        ],
    )
