"""Numerical checks of the statements made in the table of kernel cards (not proofs)."""

import numpy as np

r = np.random.default_rng(0)
L = 6
low = lambda R: np.linalg.eigvalsh(R)[0]


def angles(A):
    C = np.zeros((L, L))
    for i in range(L):
        s = 1.0
        for j in range(i):
            C[i, j] = s * np.cos(A[i, j])
            s *= np.sin(A[i, j])
        C[i, i] = s
    return C @ C.T


# CR: adding a category keeps the others unchanged, but needs its own parameter; renaming only permutes the parameters
t, p = r.exponential(size=L), r.permutation(L)
cr = lambda t: np.where(np.eye(len(t)) > 0, 1, np.exp(-t[:, None] - t))
print("CR: renaming permutes the parameters", np.allclose(cr(t)[np.ix_(p, p)], cr(t[p])))
# GD: a new category is placed without data, for any number of categories
print("GD: smallest eigenvalue for 50 categories, rho=0.01..0.99:", min(np.linalg.eigvalsh((1 - q) * np.eye(50) + q)[0] for q in (0.01, 0.5, 0.99)))
# Angles: the same angles after renaming give another model
A = r.uniform(0, np.pi, (L, L))
print("HH: same angles, two categories exchanged, difference of R:", np.abs(angles(A)[np.ix_([1, 0, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5])] - angles(A)).max())
# Latent points in the plane: 2L coordinates, 3 of them without effect (rank of the Jacobian)
z = r.normal(size=2 * L)
f = lambda z: np.exp(-((z.reshape(L, 2)[:, None] - z.reshape(L, 2)) ** 2).sum(-1))[np.tril_indices(L, -1)]
J = np.array([(f(z + 1e-5 * e) - f(z - 1e-5 * e)) / 2e-5 for e in np.eye(2 * L)])
print("Latent points: coordinates", 2 * L, "effective", np.linalg.matrix_rank(J, tol=1e-7), "expected 2L-3 =", 2 * L - 3)
# A matrix of EHH that latent points in the plane cannot give: equal correlations (regular simplex) for L=6 need dimension 5
D = np.full((L, L), 1.0) - np.eye(L)
H = np.eye(L) - 1 / L
print("Equal correlations: dimension needed", np.linalg.matrix_rank(-H @ D @ H / 2, tol=1e-9))
# Tanimoto: positive semidefinite on random fingerprints, no negative entry; equal fingerprints are identified
B = (r.random((60, 2048)) < 0.05).astype(float)
B[1] = B[0]
I = B @ B.T
T = I / (B.sum(1)[:, None] + B.sum(1) - I)
print("Tanimoto: smallest eigenvalue %.1e, smallest entry %.3f, equal fingerprints %.1f" % (low(T), T.min(), T[0, 1]))
# Absent variable, absolute exponential, theta = 1/2 on [0, 1]: valid at every scale tried
x = np.linspace(0, 1, 30)
d = np.full((31, 31), 0.5)
d[:30, :30] = np.abs(x[:, None] - x)
d[30, 30] = 0
print("Absence, absolute exponential: smallest eigenvalue %.1e; Gaussian: %.3f" % (min(low(np.exp(-s * d)) for s in np.geomspace(0.01, 100, 60)), min(low(np.exp(-s * d**2)) for s in np.geomspace(0.01, 100, 60))))
