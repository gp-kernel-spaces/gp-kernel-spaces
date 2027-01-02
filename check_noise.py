"""Where do the extreme densities of HH without penalty come from? Noise ratio and smallest predictive variance, f1, 3 points per level."""

import numpy as np
import torch
import bench as b

for s in range(12):
    X, c, y, Xt, ct, yt, L = b.data("f1", 3, s)
    for e in (1, 2):
        F = b.fit(X, c, y, L, "HH", np.random.default_rng([s, 7]), eta=e)
        p = X.shape[1]
        print(
            s,
            e,
            "noise ratio %.1e" % float(torch.exp(F["t"][p])),
            "min eig R %.1e" % float(torch.linalg.eigvalsh(F["R"])[0]),
            "NLPD %.1f" % b.score(F, X, c, Xt, ct, yt)[1],
        )
