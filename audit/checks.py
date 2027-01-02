"""Mathematical checks of statements met in the audit."""

import numpy as np

r = np.random.default_rng(0)
sq = lambda A: (A + A.T) / 2


def spd(n):
    G = r.normal(size=(n, n))
    return G @ G.T + 0.05 * np.eye(n)


def fpow(M, t):
    w, V = np.linalg.eig(M)
    return (V * w.astype(complex) ** t @ np.linalg.inv(V)).real


# rank 37: a product of PD matrices is not PD in general; the formula used is a weighted geometric mean, hence PD
bad = 0
worst = 1
asym = 0
for _ in range(500):
    n = 5
    A, B = spd(n), spd(n)
    bad += np.linalg.eigvalsh(sq(A @ B))[0] < 0
    X = fpow(B @ np.linalg.inv(A), r.uniform()) @ A
    asym = max(asym, abs(X - X.T).max() / abs(X).max())
    worst = min(worst, np.linalg.eigvalsh(sq(X))[0])
print(
    "37: product of two PD matrices with non-PD symmetric part: %d/500; geometric mean: asymmetry %.1e, min eig %.1e"
    % (bad, asym, worst)
)
# rank 22: exp(l.d + d'Ld), nonnegative l, L : sums and products of PD kernels
w = 1
for _ in range(200):
    a = r.uniform(0, 2 * np.pi, (60, 3))
    d = np.cos(a[:, None] - a[None])
    L = np.triu(r.uniform(0, 1, (3, 3)), 1)
    L = L + L.T
    K = np.exp(d @ r.uniform(0, 1, 3) + np.einsum("ijk,kl,ijl->ij", d, L, d))
    w = min(w, np.linalg.eigvalsh(K)[0] / np.linalg.eigvalsh(K)[-1])
print("22: min relative eigenvalue %.1e" % w)


# rank 43: Gaussian of the geodesic distance on the unit sphere: largest length-scale (fraction of the radius) valid for n random points
def crit(n, rng):
    X = rng.normal(size=(n, 3))
    X /= np.linalg.norm(X, axis=1)[:, None]
    D = np.arccos(np.clip(X @ X.T, -1, 1))
    f = lambda k: np.linalg.eigvalsh(np.exp(-(D**2) / 2 / k**2))[0] > -1e-12
    lo, hi = 0.02, 5.0
    for _ in range(22):
        m = (lo * hi) ** 0.5
        lo, hi = (m, hi) if f(m) else (lo, m)
    return lo


for n in (20, 50, 100, 200, 400, 800):
    print(
        "43: sphere n=%d critical length-scale median %.3f"
        % (n, np.median([crit(n, np.random.default_rng(s)) for s in range(9)]))
    )
t = np.arange(400) * 2 * np.pi / 400
D = np.abs(t[:, None] - t)
D = np.minimum(D, 2 * np.pi - D)
for k in (0.3, 0.4, 0.5, 0.7, 1):
    print(
        "43: circle, 400 points, length-scale",
        k,
        "min eig %.1e" % np.linalg.eigvalsh(np.exp(-(D**2) / 2 / k**2))[0],
    )


# ranks 19, 48: heat kernel estimated by simulated paths, circle; PSD or not
def heat(m, N, t, rng):
    c = np.arange(m) * 2 * np.pi / m
    h = np.pi / m
    e = c[:, None] + rng.normal(size=(m, N)) * t**0.5
    K = np.array(
        [
            [(np.abs((e[i] - c[j] + np.pi) % (2 * np.pi) - np.pi) < h).mean() for j in range(m)]
            for i in range(m)
        ]
    )
    return K


for m in (8, 20, 40):
    for N in (1000, 20000):
        K = [heat(m, N, 0.5, np.random.default_rng(s)) for s in range(10)]
        print(
            "19/48: %d centres, %d paths: symmetrised estimate not PSD in %d/10, median min eig/max eig %.1e"
            % (
                m,
                N,
                sum(np.linalg.eigvalsh(sq(k))[0] < -1e-12 for k in K),
                np.median(
                    [np.linalg.eigvalsh(sq(k))[0] / np.linalg.eigvalsh(sq(k))[-1] for k in K]
                ),
            )
        )
