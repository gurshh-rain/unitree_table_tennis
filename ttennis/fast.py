"""Compiled inner loops for the player (same maths as plain numpy, several times faster)."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def evaluate(c, t):
    """Position, velocity and acceleration of the degree-6 polynomials c (7, n) at time t."""
    n = c.shape[1]
    q, v, a = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        x = y = z = 0.0
        for i in range(6, -1, -1):
            z = z * t + 2.0 * y
            y = y * t + x
            x = x * t + c[i, k]
        q[k], v[k], a[k] = x, y, z
    return q, v, a


@njit(cache=True)
def solve_sym(A, b):
    """Solve a small symmetric positive definite system by Cholesky."""
    n = len(b)
    L, x = np.zeros((n, n)), b.copy()
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = math.sqrt(max(s, 1e-14)) if i == j else s / L[j, j]
    for i in range(n):
        for k in range(i):
            x[i] -= L[i, k] * x[k]
        x[i] /= L[i, i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            x[i] -= L[k, i] * x[k]
        x[i] /= L[i, i]
    return x


@njit(cache=True)
def gaps(xpos, xmat, ab, ao, tb, t1, t2):
    """Arm sphere centres, vectors from body capsules to them, and distances."""
    na, nt = len(ab), len(tb)
    c, a, b = np.zeros((na, 3)), np.zeros((nt, 3)), np.zeros((nt, 3))
    for out, body, off in ((c, ab, ao), (a, tb, t1), (b, tb, t2)):
        for i in range(len(body)):
            for r in range(3):
                out[i, r] = xpos[body[i], r]
                for k in range(3):
                    out[i, r] += xmat[body[i], 3 * r + k] * off[i, k]
    off, dist = np.zeros((na, nt, 3)), np.zeros((na, nt))
    for j in range(nt):
        d = b[j] - a[j]
        dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        for i in range(na):
            f = 0.0
            for r in range(3):
                f += (c[i, r] - a[j, r]) * d[r]
            f = min(1.0, max(0.0, f / dd))
            s = 0.0
            for r in range(3):
                off[i, j, r] = c[i, r] - a[j, r] - f * d[r]
                s += off[i, j, r] ** 2
            dist[i, j] = math.sqrt(s)
    return c, off, dist


@njit(cache=True)
def ground_forces(arms, force, moment, w_xy, w_rot, air):
    """Split a wrench over two soles at `arms` (from the centre of mass), within what soles can push."""
    G = np.zeros((6, 12))
    for i in range(2):
        r, o = arms[i], 6 * i
        for k in range(3):
            G[k, o + k] = 1.0
            G[3 + k, o + 3 + k] = 1.0
        G[3, o + 1], G[3, o + 2] = -r[2], r[1]
        G[4, o], G[4, o + 2] = r[2], -r[0]
        G[5, o], G[5, o + 1] = -r[1], r[0]
    y = np.zeros(6)
    for k in range(6):
        t = w_xy if k < 2 else 1.0 if k == 2 else w_rot
        y[k] = t * (force[k] if k < 3 else moment[k - 3])
        G[k] *= t
    lims = np.array([0.6, 0.6, 9e9, 0.024, 0.075, 0.03])
    regs = np.array([1, 1, 0.3, 10, 10, 10]) * 1e-3
    x, free, lim = np.zeros(12), np.ones(12, np.bool_), np.zeros(12)
    if air >= 0:                                     # the foot in the air can't push
        free[6 * air:6 * air + 6] = False
    for _ in range(3):
        idx = np.nonzero(free)[0]
        n = len(idx)
        rest = y.copy()
        for j in range(12):
            if not free[j]:
                rest -= G[:, j] * x[j]
        H, g = np.zeros((n, n)), np.zeros(n)
        for i in range(n):
            for k in range(6):
                g[i] += G[k, idx[i]] * rest[k]
            for j in range(n):
                for k in range(6):
                    H[i, j] += G[k, idx[i]] * G[k, idx[j]]
            H[i, i] += regs[idx[i] % 6]
        sol = solve_sym(H, g)
        for i in range(n):
            x[idx[i]] = sol[i]
        again = False
        for f in range(2):
            fz = 0.0 if f == air else max(x[6 * f + 2], 0.0)
            for k in range(6):
                j = 6 * f + k
                lim[j] = lims[k] * fz
                over = abs(x[j]) > lim[j] + 1e-9
                x[j] = fz if k == 2 else min(lim[j], max(-lim[j], x[j]))
                if over and free[j]:
                    free[j] = False
                    again = True
        if not again:
            break
    return x

