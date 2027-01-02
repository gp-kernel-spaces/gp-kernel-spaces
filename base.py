"""Predictive comparison. Protocol fixed before running.
L=6 levels, 1 continuous input, known lengthscale .3, unit variance, noise .01 (all models share them; only R is estimated).
Truths: signed (random rank-3), positive (CR matrix), groups (two anticorrelated groups, +-0.8). n=18 or 36; 40 data sets each in this first script; the reported study (complement.py, ridge.py) uses 100.
Models: CR(6 par.), F1(6), F2(12), F3(18), angles(15), one start each, analytic gradient, L-BFGS at most 10 or 200 iterations.
offlog(15), the off-diagonal entries of log R, is defined below but was not used; no result is reported for it.
Scores on 120 noisy test points: RMSE and mean negative log predictive density (NLPD). Oracle = true R.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import json
import sys
from scipy.optimize import minimize

L = 6
iu = np.tril_indices(L, -1)
d = 15
I = np.eye(L)


def angles(P):
    B = len(P)
    C = np.zeros((B, L, L))
    A = np.zeros((B, L, L))
    A[:, iu[0], iu[1]] = P
    C[:, 0, 0] = 1
    for k in range(1, L):
        s = np.ones(B)
        for j in range(k):
            C[:, k, j] = s * np.cos(A[:, k, j])
            s = s * np.sin(A[:, k, j])
        C[:, k, k] = s
    return C @ C.transpose(0, 2, 1)


def offlog(P):
    B = len(P)
    A = np.zeros((B, L, L))
    A[:, iu[0], iu[1]] = P
    A = A + A.transpose(0, 2, 1)
    x = np.zeros((B, L))
    for _ in range(300):
        w, V = np.linalg.eigh(A + x[:, None] * I)
        dg = np.einsum("bij,bj->bi", V * V, np.exp(w))
        x = x - np.log(dg)
        if np.abs(np.log(dg)).max() < 1e-11:
            break
    w, V = np.linalg.eigh(A + x[:, None] * I)
    R = (V * np.exp(w)[:, None]) @ V.transpose(0, 2, 1)
    s = np.sqrt(np.einsum("bii->bi", R))
    return R / s[:, :, None] / s[:, None]


def diag1(R):
    R[:, range(L), range(L)] = 1
    return R


def cr(P):
    return diag1(np.exp(-(P[:, :, None] + P[:, None])))


def ball(P):
    V = P.reshape(len(P), L, -1)
    W = V / np.sqrt(1 + (V**2).sum(2, keepdims=True))
    return diag1(W @ W.transpose(0, 2, 1))


def models(r):
    m = {
        "CR": (cr, np.full(L, 0.5), [(0, 8)] * L),
        "angles": (angles, np.full(d, np.pi / 2), [(1e-3, np.pi - 1e-3)] * d),
        "offlog": (offlog, np.zeros(d), [(-6, 6)] * d),
    }
    for h in (1, 2, 3):
        m[f"F{h}"] = (ball, 0.5 * r.normal(size=L * h), [(-30, 30)] * (L * h))
    return m


def obj(p, ch, c, K, y):
    m = len(p)
    e = 1e-6
    Rs = ch(np.vstack([p, p + e * np.eye(m), p - e * np.eye(m)]))
    M = Rs[0][np.ix_(c, c)] * K + 0.01 * np.eye(len(y))
    try:
        G = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        return 1e6, np.zeros(m)
    Mi = np.linalg.inv(M)
    a = Mi @ y
    Z = I[c]
    H = Z.T @ (0.5 * (Mi - np.outer(a, a)) * K) @ Z
    return 0.5 * y @ a + np.log(np.diag(G)).sum(), np.einsum(
        "ij,bij->b", H, (Rs[1 : m + 1] - Rs[m + 1 :]) / (2 * e)
    )


def truth(kind, r):
    if kind == "signed":
        W = r.normal(size=(L, 3))
        W /= np.linalg.norm(W, axis=1)[:, None]
        return W @ W.T
    if kind == "positive":
        return cr(r.exponential(0.4, (1, L)))[0]
    s = np.sign(r.permutation(L) - 2.5)
    T = 0.8 * np.outer(s, s)
    np.fill_diagonal(T, 1)
    return T


def one(kind, n, seed):
    r = np.random.default_rng([seed, n, ["signed", "positive", "groups"].index(kind)])
    T = truth(kind, r)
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

    out = {"oracle": score(T), "independent": score(I)}
    for k, (ch, p0, b) in models(r).items():
        for it in (10, 200):
            o = minimize(
                obj,
                p0,
                args=(ch, c[:n], K[:n, :n], y[:n]),
                jac=True,
                method="L-BFGS-B",
                bounds=b,
                options=dict(maxiter=it),
            )
            out[f"{k}_{it}"] = score(ch(o.x[None])[0]) + [float(o.fun)]
    return out


if __name__ == "__main__":
    kind, n = sys.argv[1], int(sys.argv[2])
    json.dump(
        [one(kind, n, s) for s in range(int(sys.argv[3]), int(sys.argv[4]))],
        open(f"pred_{kind}_{n}_{sys.argv[3]}.json", "w"),
    )
