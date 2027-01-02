"""Small numerical facts used in the text."""

import numpy as np

r = np.random.default_rng(0)
L = 6
N = 200000
ev = np.linalg.eigvalsh
# 1. 'Uniform' depends on the space
A = np.zeros((N, L, L))
C = np.zeros((N, L, L))
C[:, 0, 0] = 1
for i in range(1, L):
    s = np.ones(N)
    for j in range(i):
        a = r.random(N) * np.pi
        C[:, i, j] = s * np.cos(a)
        s = s * np.sin(a)
    C[:, i, i] = s


def pts(h):
    W = r.normal(size=(N, L, h))
    W /= np.linalg.norm(W, axis=2)[:, :, None]
    return W @ W.transpose(0, 2, 1)


for nm, R in (
    ("angles", C @ C.transpose(0, 2, 1)),
    ("points S^1", pts(2)),
    ("points S^2", pts(3)),
    ("points S^6 = uniform on elliptope", pts(L + 1)),
):
    print(
        f"{nm:36}",
        " ".join(
            "P(|R%d%d|>.5)=%.3f" % (i + 1, j + 1, (abs(R[:, i, j]) > 0.5).mean())
            for i, j in ((0, 1), (0, 5), (4, 5))
        ),
        "| median logdet %.2f" % np.median(np.linalg.slogdet(R)[1]),
    )
# check of uniformity for L=3: compare with rejection sampling from the cube
W = r.normal(size=(N, 3, 4))
W /= np.linalg.norm(W, axis=2)[:, :, None]
R = W @ W.transpose(0, 2, 1)
X = 2 * r.random((N, 3)) - 1
ok = 1 + 2 * X.prod(1) - (X**2).sum(1) > 0
print(
    "L=3 E|r12|, E det: sphere %.4f %.4f | rejection %.4f %.4f"
    % (
        abs(R[:, 0, 1]).mean(),
        np.linalg.det(R).mean(),
        abs(X[ok, 0]).mean(),
        (1 + 2 * X.prod(1) - (X**2).sum(1))[ok].mean(),
    )
)
# 2. absence: line + constant, circle + centre
u = np.array([0, 0.5, 1.0])
D = np.zeros((4, 4))
D[:3, :3] = (u[:, None] - u) ** 2
for th in (0.5, 1, 3):
    D[3, :3] = D[:3, 3] = th**2
    print(
        "line, theta",
        th,
        "min eig over t",
        min(ev(np.exp(-t * D))[0] for t in np.geomspace(1e-4, 50, 400)),
    )
a = r.random(8) * 6.28
P = np.c_[np.cos(a), np.sin(a)]
P = np.r_[P, [[0, 0]]]
D = ((P[:, None] - P) ** 2).sum(-1)
print("circle+centre min eig", min(ev(np.exp(-t * D))[0] for t in np.geomspace(1e-3, 50, 200)))
# 3. geodesic Gaussian on the circle
a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
g = abs(a[:, None] - a)
g = np.minimum(g, 2 * np.pi - g)
print(
    "geodesic Gaussian exp(-d^2/2): min eig",
    ev(np.exp(-(g**2) / 2))[0],
    " chord:",
    ev(np.exp(-((2 * np.sin(g / 2)) ** 2) / 2))[0],
)


# 4. averages: chordal mean of matrices valid; mean of angle coordinates depends on level order
def ang2R(t, L):
    C = np.zeros((L, L))
    C[0, 0] = 1
    k = 0
    for i in range(1, L):
        s = 1
        for j in range(i):
            C[i, j] = s * np.cos(t[k])
            s *= np.sin(t[k])
            k += 1
        C[i, i] = s
    return C @ C.T


def R2ang(R):
    C = np.linalg.cholesky(R)
    t = []
    for i in range(1, len(R)):
        s = 1
        for j in range(i):
            x = np.arccos(np.clip(C[i, j] / s, -1, 1))
            t.append(x)
            s *= np.sin(x)
    return np.array(t)


def rnd(L):
    W = r.normal(size=(L, L + 1))
    W /= np.linalg.norm(W, axis=1)[:, None]
    return W @ W.T


g = []
for _ in range(2000):
    A, B = rnd(4), rnd(4)
    p = r.permutation(4)
    q = np.argsort(p)
    f = lambda X, Y: ang2R((R2ang(X) + R2ang(Y)) / 2, 4)
    M1 = f(A, B)
    M2 = f(A[np.ix_(p, p)], B[np.ix_(p, p)])[np.ix_(q, q)]
    g.append(abs(M1 - M2).max())
print(
    "angle average: max entry change under relabelling, median %.3f, 90%% %.3f"
    % tuple(np.percentile(g, [50, 90]))
)
