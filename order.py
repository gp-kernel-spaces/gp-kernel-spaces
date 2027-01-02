"""Does the order in which categories are listed change the predictions? Protocol written before running.

Design: the 13 cases of bench.py, first 6 splits. Each data set is fitted in its original order and in two random orders
of the categories; nothing else changes. Models: HH (angles) by maximum likelihood, with the matrix penalty (eta=2) and with
the ridge on angles (lambda=2); CR by maximum likelihood as a control, since its parameters follow the categories.
Each fit is made with 150 iterations (as in bench.py) and with 1000, to separate early stopping from the objective.
Measure: root mean square difference between the predictive means of two orders, in units of the standard deviation of the
training output; and absolute difference of the negative log predictive density. Median over splits and orders.
Expectations: (a) CR: no effect beyond rounding. (b) Ridge: an effect that remains with 1000 iterations, because the
penalised objective itself depends on the order. (c) Matrix penalty: a smaller effect than the ridge with 1000 iterations,
because its objective does not depend on the order; what remains comes from local optima. (c) can fail.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import bench as B
import numpy as np
import torch

CASES = [(n, p) for n in B.SIZE for p in (3, 6) if (n, p) != ("servo", 6)]
METHODS = {"CR|ml": ("CR", 1, 0), "HH|ml": ("HH", 1, 0), "HH|eta": ("HH", 2, 0), "HH|ridge": ("HH", 1, 2)}
scipy_minimize = B.minimize


def predict(F, X, c, Xt, ct):
    p, t = X.shape[1], F["t"]
    D = ((Xt[:, None] - X[None]) ** 2 / (2 * torch.exp(2 * t[:p]))).sum(-1)
    return (F["mu"] + (F["R"][ct][:, c] * torch.exp(-D)) @ F["a"]).numpy()


def one(name, per, split):
    X, c, y, Xt, ct, yt, L = B.data(name, per, split)
    r = np.random.default_rng([split, 99])
    orders = [np.arange(L), r.permutation(L), r.permutation(L)]
    out = {}
    for iterations in (150, 1000):
        def minimize(*a, options, **k):
            return scipy_minimize(*a, options=dict(maxiter=iterations, maxfun=10**6), **k)
        B.minimize = minimize
        for m, (k, eta, lam) in METHODS.items():
            pred, nlpd = [], []
            for o in orders:
                o = torch.tensor(o)
                F = B.fit(X, o[c], y, L, k, np.random.default_rng([split, 7]), eta=eta, lam=lam)
                pred.append(predict(F, X, o[c], Xt, o[ct]))
                nlpd.append(B.score(F, X, o[c], Xt, o[ct], yt)[1])
            pairs = ((0, 1), (0, 2), (1, 2))
            out[f"{m}|{iterations}"] = [[float(np.sqrt(np.mean((pred[i] - pred[j]) ** 2))) for i, j in pairs],
                                        [abs(nlpd[i] - nlpd[j]) for i, j in pairs]]
    json.dump(out, open(f"order/{name}_{per}_{split}.json", "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        jobs = [(n, p, s) for s in range(6) for n, p in CASES if not os.path.exists(f"order/{n}_{p}_{s}.json")]
        run = lambda j: subprocess.run([sys.executable, "order.py", *map(str, j)], capture_output=True, text=True)
        with ThreadPoolExecutor(14) as e:
            for j, r in zip(jobs, e.map(run, jobs)):
                if r.returncode:
                    print(j, r.stderr[-300:], flush=True)
        print("done", len(os.listdir("order")))
