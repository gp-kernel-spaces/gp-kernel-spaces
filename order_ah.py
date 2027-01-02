"""Same study as order.py, for the coordinates of Archakov and Hansen (2021). Protocol written before running.

The coordinates are the off-diagonal entries of log R; the diagonal is the one that gives exp a unit diagonal. Renaming the
categories permutes them, so a ridge on them does not depend on the order, unlike a ridge on angles. They reach all
nonsingular correlation matrices, as HH does. Same 13 cases, 6 splits, orders, iterations, and start (unrelated categories).
Models: AH by maximum likelihood, with the matrix penalty (eta=2), and with the ridge on coordinates (lambda=2).
Expectations: (a) the ridge on AH is much less sensitive to the order than the ridge on angles (median 0.11 at 1000
iterations); (b) AH without penalty is also less sensitive than HH without penalty, since both the start and the steps
of the optimiser follow the categories. If (a) holds, the sensitivity of the ridge comes from angles and not from
parameters in general. No expectation on predictive densities, which are saved for the original order next to those of
unrelated categories.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import bench as B
import numpy as np
import torch
from order import CASES, predict, scipy_minimize

METHODS = {"AH|ml": (1, 0), "AH|eta": (2, 0), "AH|ridge": (1, 2)}
chart_angles = B.chart


def exp_sym(A):
    w, U = np.linalg.eigh(A)
    return w, U, (U * np.exp(w)) @ U.T


def kernel_of_exp(w):
    """Divided differences of exp, for the derivative of the matrix exponential in the eigenbasis."""
    d = w[:, None] - w
    z = np.abs(d) > 1e-9
    return np.exp(w[None]) * np.where(z, np.expm1(d) / np.where(z, d, 1), 1)


def jacobian(w, U):
    W = U[:, :, None] * U[:, None, :]
    return (W * kernel_of_exp(w)).reshape(len(w), -1) @ W.reshape(len(w), -1).T


def diagonal(A):
    """Diagonal x such that exp(A + diag x) has a unit diagonal, with the eigenvalues, eigenvectors and exponential.
    x minimises the convex function tr exp(A + diag x) - sum x: a few fixed-point steps, then damped Newton steps."""
    x = np.zeros(len(A))
    for _ in range(4):
        x = x - np.log(np.diag(exp_sym(A + np.diag(x))[2]))
    w, U, E = exp_sym(A + np.diag(x))
    for _ in range(100):
        g = np.diag(E) - 1
        if np.abs(g).max() < 1e-12:
            break
        step = np.linalg.solve(jacobian(w, U), g)
        value, t = np.trace(E) - x.sum(), 1.0
        while True:
            w, U, E = exp_sym(A + np.diag(x - t * step))
            if np.trace(E) - (x - t * step).sum() <= value + 1e-12 * abs(value) or t < 1e-6:
                break
            t /= 2
        x = x - t * step
    return x, w, U, E


class Correlation(torch.autograd.Function):
    """A (symmetric, zero diagonal) -> exp(A + diag x(A)), with the gradient of the implicit function x."""

    @staticmethod
    def forward(ctx, A):
        _, ctx.w, ctx.U, E = diagonal(A.detach().numpy())
        return torch.tensor((E + E.T) / 2)

    @staticmethod
    def backward(ctx, W):
        w, U, W = ctx.w, ctx.U, W.numpy()
        G = kernel_of_exp(w)
        H = U @ (G * (U.T @ ((W + W.T) / 2) @ U)) @ U.T
        v = np.linalg.solve(jacobian(w, U), np.diag(H))
        return torch.tensor(H - U @ (G * ((U.T * v) @ U)) @ U.T)


def chart(k, L):
    if k != "HH":
        return chart_angles(k, L)
    il = torch.tril_indices(L, L, -1)

    def f(p):
        # bench.fit centres the coordinates of HH at pi/2
        A = torch.zeros(L, L).index_put((il[0], il[1]), p - np.pi / 2)
        return Correlation.apply(A + A.T)

    return f


def one(name, per, split):
    X, c, y, Xt, ct, yt, L = B.data(name, per, split)
    r = np.random.default_rng([split, 99])
    orders = [np.arange(L), r.permutation(L), r.permutation(L)]
    B.chart = chart
    out = {"I": B.score(B.fit(X, c, y, L, "fixed", None, R0=torch.eye(L)), X, c, Xt, ct, yt)[:2]}
    for iterations in (150, 1000):
        def minimize(f, x0, bounds, options, **k):
            n = L * (L - 1) // 2
            b = bounds[:-n] + [(np.pi / 2 - 10, np.pi / 2 + 10)] * n if len(x0) > n else bounds
            return scipy_minimize(f, x0, bounds=b, options=dict(maxiter=iterations, maxfun=10**6), **k)
        B.minimize = minimize
        for m, (eta, lam) in METHODS.items():
            pred, sc = [], []
            for o in orders:
                o = torch.tensor(o)
                F = B.fit(X, o[c], y, L, "HH", np.random.default_rng([split, 7]), eta=eta, lam=lam)
                pred.append(predict(F, X, o[c], Xt, o[ct]))
                sc.append(B.score(F, X, o[c], Xt, o[ct], yt)[:2])
            pairs = ((0, 1), (0, 2), (1, 2))
            out[f"{m}|{iterations}"] = [[float(np.sqrt(np.mean((pred[i] - pred[j]) ** 2))) for i, j in pairs],
                                        [abs(sc[i][1] - sc[j][1]) for i, j in pairs], sc[0]]
    json.dump(out, open(f"order_ah/{name}_{per}_{split}.json", "w"))


if __name__ == "__main__":
    os.makedirs("order_ah", exist_ok=True)
    if len(sys.argv) > 1:
        one(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        jobs = [(n, p, s) for s in range(6) for n, p in CASES if not os.path.exists(f"order_ah/{n}_{p}_{s}.json")]
        run = lambda j: subprocess.run([sys.executable, "order_ah.py", *map(str, j)], capture_output=True, text=True)
        with ThreadPoolExecutor(12) as e:
            for j, r in zip(jobs, e.map(run, jobs)):
                if r.returncode:
                    print(j, r.stderr[-300:], flush=True)
        print("done", len(os.listdir("order_ah")))
