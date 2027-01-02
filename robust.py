"""Robustness checks asked by a reader, protocol written before running. Same 13 cases as bench.py, splits 0-9.
A. Multi-start: ML, eta=2 and lambda=2 refitted from 6 starts (start 0 = the one of bench.py, 5 random), best objective kept.
B. Wider grids: eta in {1.1,1.25,1.5,2,3,5,9,17}, lambda in {.1,.25,.5,1,2,4,8,16}, strength selected by the same 3-fold cross-validation.
Usage: robust.py A|B problem points seed"""

import bench as b
import numpy as np
import torch
import json
import sys
from scipy.optimize import minimize as _m

START = [None]
OBJ = [None]


def m2(f, x0, **k):
    if START[0] is not None:
        r = START[0]
        B = np.array(k["bounds"], float)
        x0 = np.array(x0)
        n = OBJ[1]
        x0[:n] += r.normal(0, 0.7, n)
        q = x0[n:]
        if len(q):
            x0[n:] = (
                r.uniform(0.3, np.pi - 0.3, len(q))
                if B[-1, 1] < 3.2
                else (r.uniform(0.05, 2, len(q)) if B[-1, 0] == 0 else r.normal(0, 1, len(q)))
            )
        x0 = np.clip(x0, B[:, 0], B[:, 1])
    o = _m(f, x0, **k)
    OBJ[0] = o.fun
    return o


b.minimize = m2
OBJ.append(0)
F = ("CR", "CRs", "F2", "HH")
if __name__ == "__main__":
    mode, name, per, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    X, c, y, Xt, ct, yt, L = b.data(name, per, seed)
    OBJ[1] = X.shape[1] + 1
    out = {}
    if mode == "A":
        for k in F:
            for pen, e, l in (("ml", 1, 0), ("eta", 2, 0), ("ridge", 1, 2)):
                if k == "CR" and pen == "ridge":
                    continue
                R = []
                for s in range(6):
                    START[0] = None if s == 0 else np.random.default_rng([seed, s, 5])
                    f = b.fit(X, c, y, L, k, np.random.default_rng([seed, 7]), eta=e, lam=l)
                    R.append((float(OBJ[0]), b.score(f, X, c, Xt, ct, yt)[:2]))
                out[f"{k}|{pen}"] = dict(
                    first=R[0][1],
                    best=min(R, key=lambda t: t[0])[1],
                    gain=R[0][0] - min(r[0] for r in R),
                )
        START[0] = None
        out["I"] = b.score(b.fit(X, c, y, L, "fixed", None, R0=torch.eye(L)), X, c, Xt, ct, yt)[:2]
    else:
        P = (("eta", [1.1, 1.25, 1.5, 2, 3, 5, 9, 17]), ("ridge", [0.1, 0.25, 0.5, 1, 2, 4, 8, 16]))
        full = b.sweep(X, c, y, Xt, ct, yt, L, seed, P)
        r = np.random.default_rng([seed, 11])
        fold = np.zeros(len(y), int)
        for l in range(L):
            i = np.flatnonzero(c.numpy() == l)
            fold[i] = r.permutation(np.arange(len(i)) % 3)
        cv = [
            b.sweep(
                X[fold != f],
                c[fold != f],
                y[fold != f],
                X[fold == f],
                c[fold == f],
                y[fold == f],
                L,
                seed,
                P,
            )
            for f in range(3)
        ]
        for k in F + ("mean",):
            for pen in ("eta", "ridge"):
                z = {m: np.mean([d[m][1] for d in cv]) for m in full if m.startswith(f"{k}|{pen}|")}
                if z:
                    q = min(z, key=z.get)
                    out[f"{k}|{pen}|sel"] = full[q] + [float(q.split("|")[2])]
    json.dump(out, open(f"robust/{mode}_{name}_{per}_{seed}.json", "w"))
