"""Numerical checks of the propositions (not proofs)."""

import numpy as np

r = np.random.default_rng(3)
ev = np.linalg.eigvalsh
L = 6
# threshold: along R_t the penalised objective goes to -inf iff eta<3/2
y = r.normal(size=L)
om = 1.2 * abs(y).max()
U = r.normal(size=(L, L - 2))
U /= np.linalg.norm(U, axis=1)[:, None]
V = np.c_[y / om, np.sqrt(1 - (y / om) ** 2)[:, None] * U]
R = V @ V.T
f = lambda R, e: 0.5 * L * np.log(y @ np.linalg.solve(R, y)) + (1.5 - e) * np.linalg.slogdet(R)[1]
for e in (1, 1.4, 1.5, 2):
    print(
        "eta",
        e,
        [round(float(f((1 - t) * R + t * np.eye(L), e)), 2) for t in (1e-2, 1e-5, 1e-8, 1e-11)],
    )
m = 1e9
for _ in range(20000):
    W = r.normal(size=(L, r.integers(L, L + 4)))
    W /= np.linalg.norm(W, axis=1)[:, None]
    m = min(m, f(W @ W.T, 1.5))
assert f((1 - 1e-11) * R + 1e-11 * np.eye(L), 1.4) < f((1 - 1e-5) * R + 1e-5 * np.eye(L), 1.4) - 1  # eta < 3/2: unbounded
assert f((1 - 1e-11) * R + 1e-11 * np.eye(L), 2) > f((1 - 1e-5) * R + 1e-5 * np.eye(L), 2) + 1
assert m >= 0.5 * L * np.log(y @ y / L) - 1e-9
print("min at eta=1.5: %.3f >= bound %.3f" % (m, 0.5 * L * np.log(y @ y / L)))
# det = prod sin^2
C = np.zeros((L, L))
C[0, 0] = 1
p = 1
for i in range(1, L):
    s = 1
    for j in range(i):
        a = r.random() * np.pi
        C[i, j] = s * np.cos(a)
        s *= np.sin(a)
        p *= np.sin(a) ** 2
    C[i, i] = s
assert np.isclose(np.linalg.det(C @ C.T), p)
print("det identity", np.isclose(np.linalg.det(C @ C.T), p))
# LKJ(2) from points in R^{L+3}: E log det for L=3 vs rejection with weight det
W = r.normal(size=(400000, 3, 6))
W /= np.linalg.norm(W, axis=2)[:, :, None]
d1 = np.linalg.det(W @ W.transpose(0, 2, 1)).mean()
X = 2 * r.random((2000000, 3)) - 1
d = 1 + 2 * X.prod(1) - (X**2).sum(1)
d = d[d > 0]
assert abs(d1 - (d * d).mean() / d.mean()) < 3e-3
print("LKJ2 E det: points %.4f weighted %.4f" % (d1, (d * d).mean() / d.mean()))
from math import comb
from scipy.stats import beta

print("P(|r|>.5), uniform L=6: %.4f" % (2 * beta(L / 2, L / 2).cdf(0.25)))
