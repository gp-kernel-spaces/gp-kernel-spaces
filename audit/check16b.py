"""Rank 16: does 'any graph kernel for kG2' give a valid covariance? Counterexample, then search with the paper's own choices (diffusion, graph Matern-2)."""

import numpy as np


def cov(K1, K2, l, x):
    P = 1 / K2 + 1 / l
    M = len(K1)
    d = (x[:, None] - x[None]) ** 2
    return np.block(
        [
            [K1[i, j] * P[i, j] ** -0.5 * np.exp(-d / 2 / P[i, j]) for j in range(M)]
            for i in range(M)
        ]
    )


R = np.array([[1, 0.9, 0.65], [0.9, 1, 0.9], [0.65, 0.9, 1]])
b = (1,)
for l in (1, 10, 1e3):
    for h in np.linspace(0.3, 3, 28):
        e = np.linalg.eigvalsh(cov(np.ones((3, 3)), R, l, np.arange(8) * h))
        b = min(b, (e[0] / e[-1], l, round(h, 2)))
print(
    "counterexample: eig(R)=",
    np.linalg.eigvalsh(R)[0].round(4),
    "covariance worst min/max eig %.2e at l=%s, step=%s" % b,
)
f = lambda w, V, g: (V * g(w)) @ V.T
for name, A in (
    ("path 3", np.diag([1.0, 1], 1)),
    ("path 6", np.diag(np.ones(5), 1)),
    ("star 5", np.outer([1, 0, 0, 0, 0], [0, 1, 1, 1, 1.0])),
    ("random 12", None),
):
    if A is None:
        A = np.triu((np.random.default_rng(0).random((12, 12)) < 0.3) * 1.0, 1)
    A = A + A.T
    D = np.maximum(A.sum(1), 1e-9)
    best = (1,)
    n = bad = 0
    for lap, L in (
        ("L", np.diag(D) - A),
        ("Ln", np.eye(len(A)) - A / np.sqrt(D[:, None] * D[None])),
    ):
        w, V = np.linalg.eigh(L)
        for a1 in (0.1, 1, 5, 20, 100):
            K1 = f(w, V, lambda w: np.exp(-a1 / 2 * w))
            for a2 in np.geomspace(0.05, 100, 12):
                K2 = f(w, V, lambda w: (4 / a2 + w) ** -2.0)
                if K2.min() <= 1e-12 or K1.min() < -1e-12:
                    continue
                for l in (0.1, 10, 1e3):
                    for h in (0.3, 1, 3):
                        e = np.linalg.eigvalsh(cov(K1, K2, l, np.arange(6) * h))
                        q = e[0] / e[-1]
                        n += 1
                        bad += q < -1e-8
                        best = min(best, (q, lap, a1, round(a2, 2), l, h))
    print(name, "violations", bad, "/", n, "worst %.1e" % best[0], best[1:])
