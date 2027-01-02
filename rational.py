"""Exact checks for Sections 3.2, 3.5, 3.7 and 5: rational arithmetic for the spread and the counterexample, 60 digits for the condition numbers."""

from fractions import Fraction as F
import mpmath as mp
import numpy as np

s = lambda a, b: (a - b) ** 2 / ((1 + a * a) * (1 + b * b))
phi = lambda a: ((1 - a * a) / (2 * (1 + a * a)), a / (1 + a * a))
print(
    "spread, slopes 0, 1/2, 1:",
    s(F(0), F(1)),
    ">",
    s(F(0), F(1, 2)) + s(F(1, 2), F(1)),
    "(no triangle inequality)",
)
Q = [F(k, 7) for k in range(-20, 21, 3)]
print(
    "spread = squared distance of rational points:",
    all(sum((p - q) ** 2 for p, q in zip(phi(a), phi(b))) == s(a, b) for a in Q for b in Q),
)
S = np.array([[float(s(a, b)) for a in Q] for b in Q])
print(
    "smallest eigenvalue, exp(-s): %.1e, exp(-s^2): %.3f"
    % (np.linalg.eigvalsh(np.exp(-S))[0], np.linalg.eigvalsh(np.exp(-(S**2)))[0])
)
r, t = F(9, 10), F(65, 100)
assert 1 + 2 * r * r * t - 2 * r * r - t * t == F(21, 2000) and r**4 > t
assert s(F(0), F(1)) > s(F(0), F(1, 2)) + s(F(1, 2), F(1))
assert all(sum((p - q) ** 2 for p, q in zip(phi(a), phi(b))) == s(a, b) for a in Q for b in Q)
print("det =", 1 + 2 * r * r * t - 2 * r * r - t * t, "| 0.9^4 =", r**4, "> 0.65:", r**4 > t)
mp.mp.dps = 60
n = 20
x = [mp.mpf(i) / (n - 1) for i in range(n)]
for name, k in (
    ("squared exponential", lambda u: mp.exp(-u * u / 2)),
    ("Matern-5/2", lambda u: (1 + mp.sqrt(5) * u + 5 * u * u / 3) * mp.exp(-mp.sqrt(5) * u)),
):
    K = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            K[i, j] = k(2 * abs(x[i] - x[j]))
    e = mp.eigsy(K, eigvals_only=True)
    D = np.array([[float(K[i, j]) for j in range(n)] for i in range(n)])
    try:
        np.linalg.cholesky(D)
        c = "succeeds"
    except np.linalg.LinAlgError:
        c = "fails"
    print(
        name, "condition number", mp.nstr(max(e) / min(e), 3), "| Cholesky in double precision", c
    )

# Section 3.2: Gaussian of the arc length on four directions (N, E, S, W), correlation 9/10 at 90 degrees.
a = F(9, 10)
b = a**4
det3 = (1 - b) * (1 + b - 2 * a * a)
det4 = (1 + 2 * a + b) * (1 - b) ** 2 * (1 - 2 * a + b)
assert det3 > 0 and round(float(det4 / det3), 2) == -4.74
print(
    "four directions: det of any three =", det3, "> 0 | variance of the fourth =", float(det4 / det3)
)
for n in (4, 40, 400):
    u = np.arange(n) * 2 * np.pi / n
    d = np.abs(u[:, None] - u)
    d = np.minimum(d, 2 * np.pi - d)
    K = np.exp(np.log(0.9) * (d / (np.pi / 2)) ** 2)
    print(n, "directions, smallest nugget needed: %.2f" % -np.linalg.eigvalsh(K)[0])

# Section 3.2: the same four directions in a support vector machine (north and south against east and west, unit dual weights)
from fractions import Fraction as _F
_a = _F(9, 10)
_c = [1, _a, _a**4, _a]
_w = sum((-1) ** (i + j) * _c[(i - j) % 4] for i in range(4) for j in range(4))
assert _w == 4 * (1 - 2 * _a + _a**4) == _F(-1439, 2500)
print("SVM, squared norm of the weight vector:", _w, "=", float(_w))
