"""Rank 16, accepted journal version, six-vertex experiment: kG1 = global filtering CC', C=(I+a1 L)^-1; kG2 = graph Matern-2, (4/a2 I+L)^-2; unnormalised Laplacian.
Criterion (exact, scalar inputs): kG1 * exp(-s/kG2) positive semidefinite for all s>=0. All connected graphs with 6 vertices.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import networkx as nx

G = [g for g in nx.graph_atlas_g() if g.number_of_nodes() == 6 and nx.is_connected(g)]
tot = bad = 0
per = []
worst = (0,)
A1 = np.geomspace(0.01, 100, 13)
A2 = np.geomspace(0.01, 100, 13)
for q, g in enumerate(G):
    L = nx.laplacian_matrix(g).toarray().astype(float)
    w, V = np.linalg.eigh(L)
    w = np.maximum(w, 0)
    b = 0
    for a1 in A1:
        K1 = (V * (1 + a1 * w) ** -2.0) @ V.T
        for a2 in A2:
            K2 = (V * (4 / a2 + w) ** -2.0) @ V.T
            tot += 1
            if K2.min() <= 0:
                continue
            I = 1 / K2
            m = I.min()
            S = (
                np.geomspace(1e-3, 1e2, 40) / np.median(I - m + 1e-300)
                if np.median(I - m) > 0
                else [1.0]
            )
            M = K1[None] * np.exp(-np.array(S)[:, None, None] * (I - m)[None])
            e = np.linalg.eigvalsh(M)
            r = (e[:, 0] / e[:, -1]).min()
            if r < -1e-8:
                b += 1
            if r < worst[0]:
                worst = (r, q, round(a1, 3), round(a2, 3))
    per.append(b / 169)
    bad += b
print(
    len(G),
    "graphs; parameter pairs not valid: %.1f%%" % (100 * bad / tot),
    "; graphs with at least one violation:",
    sum(p > 0 for p in per),
    "; worst min/max eig %.1e" % worst[0],
    worst[1:],
)
print("share per graph, quartiles", np.percentile(per, [0, 25, 50, 75, 100]).round(2))
