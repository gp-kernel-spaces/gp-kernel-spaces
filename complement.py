"""Does combining spaces help? Protocol fixed before running.
Data, truths, scores: base.py (same seeds as the short note, 100 data sets per case).
Set (configuration space): CR(6), CRs(6)=F1, F2(12), HH(15).  Optimisation: each in its own chart, one start, L-BFGS <=200 it.
Penalty (matrix space): -(eta-1) log det R, i.e. an LKJ(eta) density on the elliptope read as a function of R, not of the chart. eta=1 is maximum likelihood; eta=2 is the prespecified value; 1.5, 3, 5 are a sensitivity check.
Average (matrix space, convexity): mean of the four estimated matrices, for each eta."""

import sys
import json
import numpy as np
import base as B
from scipy.optimize import minimize

L, d, I = B.L, B.d, np.eye(B.L)


def models(r):
    v = 0.5 * r.normal(size=2 * L)
    return {
        "CR": (B.cr, np.full(L, 0.5), [(0, 8)] * L),
        "CRs": (B.ball, v[:L], [(-30, 30)] * L),
        "F2": (B.ball, v, [(-30, 30)] * (2 * L)),
        "HH": (B.angles, np.full(d, np.pi / 2), [(1e-3, np.pi - 1e-3)] * d),
    }


def obj(p, ch, c, K, y, eta):
    f, g = B.obj(p, ch, c, K, y)
    if eta == 1 or f >= 1e6:
        return f, g
    m = len(p)
    e = 1e-6
    R = ch(np.vstack([p, p + e * np.eye(m), p - e * np.eye(m)]))
    s, l = np.linalg.slogdet(R[0])
    if s <= 0 or l < -60:
        return 1e6, np.zeros(m)
    return f - (eta - 1) * l, g - (eta - 1) * np.einsum(
        "ij,bji->b", np.linalg.inv(R[0]), (R[1 : m + 1] - R[m + 1 :]) / (2 * e)
    )


def one(kind, n, seed, etas):
    r = np.random.default_rng([seed, n, ["signed", "positive", "groups"].index(kind)])
    T = B.truth(kind, r)
    nt = 120
    c = np.r_[np.tile(np.arange(L), n // L), np.tile(np.arange(L), nt // L)]
    x = r.random(n + nt)
    K = np.exp(-((x[:, None] - x) ** 2) / 0.18)
    y = np.linalg.cholesky(T[np.ix_(c, c)] * K + 0.01 * np.eye(n + nt)) @ r.normal(size=n + nt)

    def score(R):
        S = R[np.ix_(c, c)] * K
        A = np.linalg.solve(S[:n, :n] + 0.01 * np.eye(n), S[:n, n:])
        mu = A.T @ y[:n]
        v = 1.01 - (A * S[:n, n:]).sum(0)
        e = y[n:] - mu
        return [
            float(np.sqrt((e**2).mean())),
            float((0.5 * np.log(2 * np.pi * v) + e**2 / 2 / v).mean()),
        ]

    out = {"true": score(T), "none": score(I)}
    M = models(r)
    for eta in etas:
        Rs = []
        for k, (ch, p0, b) in M.items():
            o = minimize(
                obj,
                p0,
                args=(ch, c[:n], K[:n, :n], y[:n], eta),
                jac=True,
                method="L-BFGS-B",
                bounds=b,
                options=dict(maxiter=200),
            )
            R = ch(o.x[None])[0]
            Rs.append(R)
            out[f"{k}|{eta:g}"] = score(R)
        out[f"mean|{eta:g}"] = score(np.mean(Rs, 0))
    return out


if __name__ == "__main__":
    k, n, a, b, tag = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]
    et = [float(t) for t in sys.argv[6:]]
    json.dump([one(k, n, s, et) for s in range(a, b)], open(f"results/{tag}_{k}_{n}_{a}.json", "w"))
