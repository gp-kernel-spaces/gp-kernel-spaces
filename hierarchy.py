"""Hierarchical domain: m in {1,2,3} layers, units u1,u2,u3 in [0,1], u_i present iff i<=m, plus a neutral z in [0,1].
Kernel exp(-t sum_i d_i^q) with the included-excluded distance (theta_i = theta) ; validity over scales t.
"""

import numpy as np

ev = np.linalg.eigvalsh
r = np.random.default_rng(0)
T = np.geomspace(1e-3, 30, 40)


def dist(m, U, z, q, th, emb="line"):
    n = len(m)
    P = np.arange(1, 4) <= m[:, None]
    D = abs(z[:, None] - z) ** q + abs(m[:, None] - m) ** q / 2**q
    for i in range(3):
        u = U[:, i]
        d = (
            abs(u[:, None] - u)
            if emb == "line"
            else 2 * abs(np.sin((np.arctan(u)[:, None] - np.arctan(u))))
        )
        p = P[:, i]
        both = p[:, None] & p
        one = p[:, None] ^ p
        D = D + both * d**q + one * th**q
    return D


def test(q, th, emb="line", N=100, n=40):
    b = []
    fr = []
    for _ in range(N):
        m = r.integers(1, 4, n)
        U = r.random((n, 3))
        z = r.random(n)
        D = dist(m, U, z, q, th, emb)
        e = np.array([ev(np.exp(-t * D))[0] for t in T])
        b.append(e.min())
        fr.append((e < -1e-9).mean())
    return "designs with a negative eigenvalue %3d%%, worst %.1e, share of scales %.2f" % (
        100 * np.mean(np.array(b) < -1e-9),
        min(b),
        np.mean(fr),
    )


for q, th, emb in (
    (2, 0.5, "line"),
    (2, 1, "line"),
    (1, 0.5, "line"),
    (1, 0.25, "line"),
    (1, 0.1, "line"),
    (2, 1, "circle"),
    (2, 0.5, "circle"),
):
    print("q", q, "theta", th, emb, ":", test(q, th, emb))
# radii of (Y,d^q): c'D^{-1}1: r^2 = 1/(2*1'D^-1 1)
rad = lambda D: 1 / (2 * np.linalg.solve(D, np.ones(len(D))).sum())
u = np.sort(r.random(12))
u = (u - u[0]) / (u[-1] - u[0])
print("interval q=1: r^2", rad(abs(u[:, None] - u)), "(l/4=.25)")
for L in (2, 3, 5, 20):
    print("Hamming L", L, "r^2", rad(1 - np.eye(L)), "(L-1)/2L", (L - 1) / 2 / L)
# Hamming, q=2, theta=1/2, L=3: invalid; theta^2=1/3: valid
for th in (0.5, np.sqrt(1 / 3)):
    D = np.ones((4, 4)) - np.eye(4)
    D[3, :3] = D[:3, 3] = th**2
    print("Hamming L=3 q=2 theta %.3f min eig %.4f" % (th, min(ev(np.exp(-t * D))[0] for t in T)))
# imputation: same design, two vectors
print(
    "no treatment: correlation between two encodings of one design, u3 excluded but 0.1 vs 0.9, t=2:",
    np.exp(-2 * 0.8**2).round(3),
)
# Euclidean sum of the contributions: a valid distance whose exponential is not a kernel (50 digits)
import itertools
import mpmath as mp

mp.mp.dps = 50
V = [mp.mpf(0), mp.mpf(1) / 2, mp.mpf(1), None]
P = list(itertools.product(V, repeat=3))
for p in (1, 2):
    K = mp.matrix(64)
    for i, x in enumerate(P):
        for j, y in enumerate(P):
            s = mp.mpf(0)
            for a, b in zip(x, y):
                if (a is None) != (b is None):
                    s += mp.mpf(1) / 2**p + (mp.mpf(1) / 10) ** p
                elif a is not None:
                    s += abs(a - b) ** p
            K[i, j] = mp.exp(-(s ** (mp.mpf(1) / p)) / 100)
    print("three optional variables, p =", p, "min eig", mp.nstr(min(mp.eigsy(K, eigvals_only=True)), 3))

# nested variables present according to a controlling variable with a small weight (Appendix A): the condition is theta + c >= 1/4 for q = 1
r = np.random.default_rng(0)
for q, th in ((1, 0.5), (1, 0.25), (1, 0.1), (2, 0.5), (2, 1)):
    bad = 0
    for _ in range(100):
        m, U, z = r.integers(0, 4, 40), r.random((40, 3)), r.random(40)
        P = np.arange(1, 4) <= m[:, None]
        D = abs(z[:, None] - z) ** q + (0.05 * abs(m[:, None] - m)) ** q
        for i in range(3):
            p = P[:, i]
            D = D + (p[:, None] & p) * abs(U[:, i][:, None] - U[:, i]) ** q + (p[:, None] ^ p) * th**q
        bad += min(ev(np.exp(-t * D))[0] for t in T) < -1e-9
    print("light controlling variable, q", q, "theta", th, ": designs with a negative eigenvalue", bad, "of 100")
