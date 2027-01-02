"""Public benchmarks. Protocol fixed before running.
Problems: f1 (13 levels), f2 (10), beam (12), borehole (12), piston (15), definitions of Carpintero Perez et al. (2025);
real data (UCI): cars (log price, make = 15 levels with >= 6 cars, 4 continuous inputs), servo (motor x screw = 25 levels, of which 22 have enough points, 2 continuous).
Training: 3 or 6 points per level (servo: 3 only); 20 replications; test: 300 new points, or the remaining rows.
Model: constant mean, variance, noise ratio, one length-scale per continuous input (Gaussian kernel), all estimated by maximum likelihood with R.
Families: CR, CRs (= signed, dim 1), F2 (dim 2), HH (angles). One start, L-BFGS-B, at most 150 iterations.
Penalties: matrix -(eta-1) log det R, eta in {1.5,2,3,5}; ridge lam/2 |p-p_I|^2, lam in {.5,1,2,4} (not defined for CR). Reference: none (maximum likelihood); R = I.
"sel": strength (penalties only, not ML) chosen by 3-fold cross-validation of the log predictive density, folds balanced
over levels, all parameters re-estimated in each fold. (Changed before the main run: on trial seed 900, leave-one-out with fixed parameters always
chose the weakest penalty.)
Averages: mean of the matrices of CRs, F2, HH (same three for both penalties), continuous parameters re-estimated with R fixed.
Questions: (1) eta=2 against maximum likelihood; (2) selected matrix penalty against selected ridge; (3) averages against single families.
Scores: RRMSE and NLPD on the standardised output; medians over replications, paired comparisons."""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
import json
import csv
import time
import numpy as np
import torch
from scipy.optimize import minimize

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
D = os.path.dirname(os.path.abspath(__file__)) + "/data/"
SIZE = dict(
    f1=(13, 1),
    f2=(10, 1),
    beam=(12, 2),
    borehole=(12, 6),
    piston=(15, 5),
    cars=(15, 4),
    servo=(25, 2),
)


def fun(name, X, c):
    s = lambda j, a, b: a + (b - a) * X[:, j]
    z = c + 1
    if name == "f1":
        return np.cos(3.5 * np.pi * X[:, 0] + (0.4 + z / 15) * (z > 9) - z / 20)
    if name == "f2":
        x = X[:, 0]
        return np.where(
            z <= 4,
            x + 0.01 * (x - 0.5) ** 2 * z / 10,
            np.where(
                z <= 7,
                0.9 * np.cos(2 * np.pi * (x + (z - 4) * z / 20)) * np.exp(-x),
                -0.7 * np.cos(2 * np.pi * (x + (z - 7) * z / 20)) * np.exp(-x),
            ),
        )
    if name == "beam":
        return s(0, 10, 20) ** 3 / (
            3
            * s(1, 1, 2) ** 2
            * np.array(
                [
                    0.0833,
                    0.139,
                    0.380,
                    0.0796,
                    0.133,
                    0.363,
                    0.0859,
                    0.136,
                    0.360,
                    0.0922,
                    0.138,
                    0.369,
                ]
            )[c]
        )
    if name == "borehole":
        rw, Hl = np.linspace(0.05, 0.15, 3)[c // 4], np.linspace(700, 820, 4)[c % 4]
        r, Tu, Hu, Tl, Le, K = (
            s(0, 100, 50000),
            s(1, 63070, 115000),
            s(2, 990, 1110),
            s(3, 63.1, 116),
            s(4, 1120, 1680),
            s(5, 9855, 12045),
        )
        g = np.log(r / rw)
        return 2 * np.pi * Tu * (Hu - Hl) / g / (1 + 2 * Le * Tu / (g * rw**2 * K) + Tu / Tl)
    if name == "piston":
        P0, k = np.linspace(90000, 110000, 3)[c // 5], np.linspace(1000, 5000, 5)[c % 5]
        M, S, V0, Ta, T0 = (
            s(0, 30, 60),
            s(1, 0.005, 0.02),
            s(2, 0.002, 0.01),
            s(3, 290, 296),
            s(4, 340, 360),
        )
        A = P0 * S + 19.62 * M - k * V0 / S
        V = S / (2 * k) * (np.sqrt(A**2 + 4 * k * P0 * V0 * Ta / T0) - A)
        return 2 * np.pi * np.sqrt(M / (k + S**2 * P0 * V0 * Ta / (T0 * V**2)))


def real(name):
    if name == "cars":
        r = [
            x for x in csv.reader(open(D + "auto.csv")) if len(x) > 20 and "?" not in (x[25], x[21])
        ]
        lab = [x[2] for x in r]
        X = np.array([[float(x[j]) for j in (11, 13, 16, 21)] for x in r])
        y = np.log([float(x[25]) for x in r])
        m = 6
    else:
        r = [x for x in csv.reader(open(D + "servo.csv")) if len(x) > 3]
        lab = [x[0].strip() + x[1].strip() for x in r]
        X = np.array([[float(x[2]), float(x[3])] for x in r])
        y = np.log([float(x[4]) for x in r])
        m = 4
    keep = sorted(l for l in set(lab) if lab.count(l) >= m)
    i = [j for j, l in enumerate(lab) if l in keep]
    X = X[i]
    return (
        (X - X.min(0)) / np.ptp(X, 0),
        np.array([keep.index(lab[j]) for j in i]),
        np.array(y)[i],
        len(keep),
    )


def data(name, per, seed):
    r = np.random.default_rng([seed, per, sorted(SIZE).index(name)])
    L, p = SIZE[name]
    if name in ("cars", "servo"):
        X, c, y, L = real(name)
        tr = np.zeros(len(y), bool)
        for l in range(L):
            tr[r.permutation(np.flatnonzero(c == l))[:per]] = True
        if per * L > 0.8 * len(y):
            raise SystemExit("too few test points")
    else:
        lhs = lambda n: (np.argsort(r.random((n, p)), 0) + r.random((n, p))) / n
        c = np.r_[r.permutation(np.repeat(np.arange(L), per)), np.tile(np.arange(L), 300 // L)]
        n = L * per
        X = np.vstack([lhs(n), lhs(len(c) - n)])
        y = fun(name, X, c)
        tr = np.arange(len(c)) < n
    m, s = y[tr].mean(), y[tr].std()
    y = (y - m) / s
    T = torch.tensor
    return T(X[tr]), T(c[tr]), T(y[tr]), T(X[~tr]), T(c[~tr]), T(y[~tr]), L


def chart(k, L):
    I = torch.eye(L)
    il = torch.tril_indices(L, L, -1)
    off = 1 - I
    if k == "CR":
        return lambda p: torch.exp(-(p[:, None] + p[None])) * off + I
    if k in ("CRs", "F2"):

        def f(p):
            V = p.view(L, -1)
            W = V / torch.sqrt(1 + (V**2).sum(1, keepdim=True))
            return (W @ W.T) * off + I

        return f

    def f(p):
        A = torch.zeros(L, L).index_put((il[0], il[1]), p)
        lo = torch.tril(torch.ones(L, L), -1)
        s = torch.where(lo > 0, torch.sin(A), torch.ones(L, L))
        cp = torch.cumprod(torch.cat([torch.ones(L, 1), s[:, :-1]], 1), 1)
        C = cp * (torch.cos(A) * lo + I)
        return C @ C.T

    return f


FITS = []  # one record per fit: convergence, iterations, objective, reason of the stop


def fit(X, c, y, L, k, r, eta=1, lam=0, R0=None):
    p, n = X.shape[1], len(y)
    D2 = (X[:, None] - X[None]) ** 2
    one = torch.ones(n)
    m = {"CR": L, "CRs": L, "F2": 2 * L, "HH": L * (L - 1) // 2, "fixed": 0}[k]
    b = [(np.log(0.05), np.log(20))] * p + [(np.log(1e-6), np.log(1.0))]
    q0 = np.r_[np.full(p, np.log(0.5)), np.log(1e-2)]
    cen = 0.0
    if k == "CR":
        q, bb = np.full(L, 0.3), [(0, 8)]
    elif k == "HH":
        q, bb, cen = np.full(m, np.pi / 2), [(1e-3, np.pi - 1e-3)], np.pi / 2
    elif k == "fixed":
        q, bb = np.zeros(0), []
    else:
        q, bb = 0.5 * r.normal(size=m), [(-30, 30)]
    ch = chart(k, L) if k != "fixed" else lambda _: R0

    def parts(t):
        R = ch(t[p + 1 :])
        Kc = torch.exp(-(D2 / (2 * torch.exp(2 * t[:p]))).sum(-1))
        return R, R[c][:, c] * Kc + torch.exp(t[p]) * torch.eye(n)

    def stat(M):
        C = torch.linalg.cholesky(M)
        Z = torch.cholesky_solve(torch.stack([y, one], 1), C)
        mu = (one @ Z[:, 0]) / (one @ Z[:, 1])
        a = Z[:, 0] - mu * Z[:, 1]
        return C, mu, a, ((y - mu) @ a) / n

    def f(v):
        t = torch.tensor(v, requires_grad=True)
        try:
            R, M = parts(t)
            C, mu, a, s2 = stat(M)
            l = n / 2 * torch.log(s2) + torch.log(torch.diagonal(C)).sum()
            if eta > 1:
                l = l - (eta - 1) * 2 * torch.log(torch.diagonal(torch.linalg.cholesky(R))).sum()
            if lam:
                l = l + lam / 2 * ((t[p + 1 :] - cen) ** 2).sum()
            (g,) = torch.autograd.grad(l, t)
            l = float(l)
            g = g.numpy()
            if not np.isfinite(l) or not np.isfinite(g).all():
                raise ValueError
            return l, g
        except (torch.linalg.LinAlgError, ValueError):
            return 1e6, np.zeros(len(v))

    o = minimize(
        f, np.r_[q0, q], jac=True, method="L-BFGS-B", bounds=b + bb * m, options=dict(maxiter=150)
    )
    t = torch.tensor(o.x)
    with torch.no_grad():
        R, M = parts(t)
        C, mu, a, s2 = stat(M)
        Q = torch.cholesky_inverse(C)
        v = s2 / torch.diagonal(Q)
        e = a / torch.diagonal(Q)
        loo = float((-0.5 * torch.log(2 * np.pi * v) - e**2 / 2 / v).mean())
    fit_info = dict(converged=bool(o.success), iterations=int(o.nit), objective=float(o.fun), stop=str(o.message))
    FITS.append(dict(kernel=k, eta=eta, lam=lam, n=n, **fit_info))
    return dict(R=R, t=t, C=C, mu=mu, a=a, s2=s2, loo=loo, **fit_info)


def score(F, X, c, Xt, ct, yt):
    p = X.shape[1]
    t = F["t"]
    K = F["R"][ct][:, c] * torch.exp(
        -(((Xt[:, None] - X[None]) ** 2) / (2 * torch.exp(2 * t[:p]))).sum(-1)
    )
    m = F["mu"] + K @ F["a"]
    w = torch.linalg.solve_triangular(F["C"], K.T, upper=False)
    v = F["s2"] * (1 + torch.exp(t[p]) - (w**2).sum(0)).clamp_min(1e-10)
    e = yt - m
    return [
        float(torch.sqrt((e**2).mean() / ((yt - yt.mean()) ** 2).mean())),
        float((0.5 * torch.log(2 * np.pi * v) + e**2 / 2 / v).mean()),
        F["loo"],
    ]


def sweep(X, c, y, Xt, ct, yt, L, seed, penalties):
    S = lambda F: score(F, X, c, Xt, ct, yt)[:2]
    out = {}
    for pen, grid in penalties:
        for g in grid:
            R = []
            for k in ("CR", "CRs", "F2", "HH"):
                if pen == "ridge" and k == "CR":
                    continue
                F = fit(
                    X,
                    c,
                    y,
                    L,
                    k,
                    np.random.default_rng([seed, 7]),
                    eta=g if pen == "eta" else 1,
                    lam=g if pen == "ridge" else 0,
                )
                out[f"{k}|{pen}|{g}"] = S(F)
                if k != "CR":
                    R.append(F["R"])
            out[f"mean|{pen}|{g}"] = S(fit(X, c, y, L, "fixed", None, R0=sum(R) / 3))
    return out


def one(name, per, seed):
    X, c, y, Xt, ct, yt, L = data(name, per, seed)
    P = (("eta", [1.5, 2, 3, 5]), ("ridge", [0.5, 1, 2, 4]))
    out = sweep(X, c, y, Xt, ct, yt, L, seed, (("ml", [0]),) + P)
    out["I"] = score(fit(X, c, y, L, "fixed", None, R0=torch.eye(L)), X, c, Xt, ct, yt)[:2]
    r = np.random.default_rng([seed, 11])
    fold = np.zeros(len(y), int)
    for l in range(L):
        i = np.flatnonzero(c.numpy() == l)
        fold[i] = r.permutation(np.arange(len(i)) % 3)
    cv = [
        sweep(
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
    for k in ("CR", "CRs", "F2", "HH", "mean"):
        for pen in ("eta", "ridge"):
            z = {m: np.mean([d[m][1] for d in cv]) for m in out if m.startswith(f"{k}|{pen}|")}
            if z:
                b = min(z, key=z.get)
                out[f"{k}|{pen}|sel"] = out[b] + [float(b.split("|")[2])]
    return out


if __name__ == "__main__":
    name, per, a, b = sys.argv[1], *map(int, sys.argv[2:5])
    for s in range(a, b):
        t = time.time()
        FITS.clear()
        o = one(name, per, s)
        H = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(H + "/bench_fits", exist_ok=True)
        json.dump(FITS, open(H + f"/bench_fits/{name}_{per}_{s}.json", "w"))
        json.dump(
            o,
            open(os.path.dirname(os.path.abspath(__file__)) + f"/bench/{name}_{per}_{s}.json", "w"),
        )
        print(name, per, s, round(time.time() - t, 1), flush=True)
