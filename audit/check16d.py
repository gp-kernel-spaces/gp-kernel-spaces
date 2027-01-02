"""Direct check of check16c.py on the full covariance (24)-(26), 6 vertices, inputs in [0,5] as in the paper, 20 inputs per vertex, l=10."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import networkx as nx
import warnings

warnings.filterwarnings("ignore")
G = [g for g in nx.graph_atlas_g() if g.number_of_nodes() == 6 and nx.is_connected(g)]
r = np.random.default_rng(0)
x = np.sort(r.uniform(0, 5, 20))
d = (x[:, None] - x[None]) ** 2
tot = bad = 0
W = []
gr = set()
for q, g in enumerate(G):
    L = nx.laplacian_matrix(g).toarray().astype(float)
    w, V = np.linalg.eigh(L)
    w = np.maximum(w, 0)
    for a1 in (0.1, 0.3, 1, 3, 10):
        K1 = (V * (1 + a1 * w) ** -2.0) @ V.T
        for a2 in (0.1, 0.3, 1, 3, 10):
            K2 = (V * (4 / a2 + w) ** -2.0) @ V.T
            if K2.min() <= 0:
                continue
            P = 1 / K2 + 0.1
            K = (K1 / np.sqrt(P))[:, None, :, None] * np.exp(
                -d[None, :, None, :] / 2 / P[:, None, :, None]
            )
            e = np.linalg.eigvalsh(K.reshape(120, 120))
            z = e[0] / e[-1]
            tot += 1
            bad += z < -1e-10
            W.append((z, q, a1, a2))
            if z < -1e-10:
                gr.add(q)
print(
    "full covariance: %d of %d not PSD (%.1f%%), %d of %d graphs, worst %.1e"
    % (bad, tot, 100 * bad / tot, len(gr), len(G), min(W)[0]),
    min(W)[1:],
)
