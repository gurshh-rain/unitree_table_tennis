"""The compiled loops agree with plain numpy versions of the same maths."""
import numpy as np

from ttennis import fast

rng = np.random.default_rng(0)


def test_evaluate():
    for _ in range(50):
        c, t = rng.normal(size=(7, 10)), rng.uniform(0, 1)
        k = np.arange(7)
        q, v, a = fast.evaluate(c, t)
        assert np.allclose(q, t**k @ c)
        assert np.allclose(v, (k * t ** np.maximum(k - 1, 0)) @ c)
        assert np.allclose(a, (k * (k - 1) * t ** np.maximum(k - 2, 0)) @ c)


def test_solve():
    for _ in range(50):
        J, b = rng.normal(size=(6, 10)), rng.normal(size=6)
        A = J @ J.T + 1e-5 * np.eye(6)
        assert np.allclose(fast.solve_sym(A, b), np.linalg.solve(A, b))


def test_gaps():
    xpos, xmat = rng.normal(size=(8, 3)), np.stack([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(8)])
    ab, tb = np.array([0, 1, 2, 3, 3]), np.array([4, 5, 6, 7])
    ao, t1, t2 = rng.normal(size=(5, 3)), rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    c = xpos[ab] + np.einsum("nij,nj->ni", xmat[ab], ao)
    a = xpos[tb] + np.einsum("nij,nj->ni", xmat[tb], t1)
    b = xpos[tb] + np.einsum("nij,nj->ni", xmat[tb], t2)
    d, ca = b - a, c[:, None] - a
    f = np.clip((ca * d).sum(-1) / (d * d).sum(-1), 0, 1)
    off = ca - f[..., None] * d
    got = fast.gaps(xpos, xmat.reshape(8, 9), ab, ao, tb, t1, t2)
    for x, y in zip(got, (c, off, np.linalg.norm(off, axis=-1))):
        assert np.allclose(x, y)


def reference_forces(arms, force, moment, w_xy, w_rot, air):
    G = np.zeros((6, 12))
    for i, r in enumerate(arms):
        G[:3, 6 * i:6 * i + 3] = np.eye(3)
        G[3:, 6 * i:6 * i + 3] = [[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]]
        G[3:, 6 * i + 3:6 * i + 6] = np.eye(3)
    T = np.array([w_xy, w_xy, 1.0, w_rot, w_rot, w_rot])
    A, y = G * T[:, None], T * np.concatenate([force, moment])
    reg = 1e-3 * np.tile([1, 1, 0.3, 10, 10, 10], 2)
    x, free = np.zeros(12), np.ones(12, bool)
    if air >= 0:
        free[6 * air:6 * air + 6] = False
    for _ in range(3):
        Af = A[:, free]
        x[free] = np.linalg.solve(Af.T @ Af + np.diag(reg[free]), Af.T @ (y - A[:, ~free] @ x[~free]))
        fz = np.maximum(x[[2, 8]], 0.0)
        if air >= 0:
            fz[air] = 0.0
        lim = np.concatenate([np.array([0.6, 0.6, 9e9, 0.024, 0.075, 0.03]) * z for z in fz])
        over = np.abs(x) > lim + 1e-9
        x = np.clip(x, -lim, lim)
        x[[2, 8]] = fz
        if not (over & free).any():
            break
        free &= ~over
    return x


def test_ground_forces():
    for i in range(300):
        arms = np.array([[0, 0.17, -0.65], [0, -0.17, -0.65]]) + rng.normal(size=(2, 3)) * 0.05
        force, moment = np.array([0, 0, 340]) + rng.normal(size=3) * 80, rng.normal(size=3) * 40
        args = arms, force, moment, 0.3, 1.0, i % 3 - 1
        assert np.allclose(fast.ground_forces(*args), reference_forces(*args), atol=1e-5)
