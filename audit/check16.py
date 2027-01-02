"""Rank 16, graph process convolution with choices (24)-(26): k_mm'(x,x') = kG1(m,m') |P|^-1/2 exp(-|x-x'|^2/(2 P)), P = 1/kG2(m,m') + 1/l, D input dimensions.
kG1 = diffusion, kG2 = graph Matern-2 (the choices of the experiments). Is the full covariance positive semidefinite?
"""

import numpy as np


def graph(M, k, rng):
    X = rng.uniform(size=(M, 2))
    d = ((X[:, None] - X[None]) ** 2).sum(-1)
    A = np.zeros((M, M))
    for i in range(M):
        A[i, np.argsort(d[i])[1 : k + 1]] = 1
    A = np.maximum(A, A.T)
    D = A.sum(1)
    return np.diag(D) - A, np.eye(M) - A / np.sqrt(D[:, None] * D[None])


f = lambda w, V, g: (V * g(w)) @ V.T
for square in (0, 1):
    for M, k in ((20, 5), (45, 10)):
        tot = bad = 0
        worst = (0, None)
        neg = 0
        for s in range(4):
            rng = np.random.default_rng(s)
            L, Ln = graph(M, k, rng)
            w, V = np.linalg.eigh(Ln)
            for a1 in (0.1, 1, 5):
                for a2 in (0.1, 1, 5, 20):
                    K1 = f(w, V, lambda w: np.exp(-a1 / 2 * w))
                    K2 = f(w, V, lambda w: (4 / a2 + w) ** -2.0)
                    if square:
                        K1, K2 = K1 @ K1.T, K2 @ K2.T
                    for l in (1, 10, 100):
                        if K2.min() <= 0:
                            neg += 1
                            continue
                        P = 1 / K2 + 1 / l
                        x = np.linspace(0, 1, 6)[:, None] * 5
                        d = (x - x.T) ** 2
                        K = np.block(
                            [
                                [
                                    K1[i, j] * P[i, j] ** -0.5 * np.exp(-d / 2 / P[i, j])
                                    for j in range(M)
                                ]
                                for i in range(M)
                            ]
                        )
                        e = np.linalg.eigvalsh((K + K.T) / 2)
                        q = e[0] / e[-1]
                        tot += 1
                        bad += q < -1e-8
                        if q < worst[0]:
                            worst = (q, (s, a1, a2, l))
        print(
            "K=B B'" if square else "K=B",
            "M",
            M,
            "k",
            k,
            "| not PSD:",
            bad,
            "/",
            tot,
            "| worst min/max eigenvalue %.1e" % worst[0],
            worst[1],
            "| skipped",
            neg,
        )
