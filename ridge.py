"""Competitor: a ridge penalty lam/2*|p-p_I|^2 on each family's own coordinates, p_I = independence (v=0; angles pi/2).
lam=2 is prespecified: for angles it matches -(eta-1)log det at eta=2 to second order near I. 0.5, 1, 4: sensitivity.
CR is left out: in its coordinates independence is at infinity, so the penalty is not defined. Same data and scores as complement.py.
"""

import sys
import json
import numpy as np
import base as B
import complement as C
from scipy.optimize import minimize


def make(lam):
    def obj(p, ch, c, K, y, eta):
        f, g = B.obj(p, ch, c, K, y)
        if f >= 1e6:
            return f, g
        q = p - (np.pi / 2 if ch is B.angles else 0)
        return f + lam / 2 * q @ q, g + lam * q

    return obj


_m = C.models
C.models = lambda r: {k: v for k, v in _m(r).items() if k != "CR"}
if __name__ == "__main__":
    k, n, a, b = sys.argv[1], *map(int, sys.argv[2:5])
    out = [{} for _ in range(a, b)]
    for lam in (0.5, 1, 2, 4):
        C.obj = make(lam)
        for o, s in zip(out, range(a, b)):
            o.update({m.replace("|1", f"|{lam:g}"): v for m, v in C.one(k, n, s, [1]).items()})
    json.dump(out, open(f"results/ridge_{k}_{n}_{a}.json", "w"))
