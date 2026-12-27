"""Table tennis ball physics: flight (gravity, drag, Magnus) and spinning bounces.

SI units, z up, origin on the floor under the middle of the net, x along the table.
Vectors are plain 3-tuples of floats: at these sizes that is much faster than numpy.
Spin w is in rad/s. For a ball travelling +x, topspin is +y (it dips).
"""
import math

from numba import njit

R, M = 0.020, 0.0027
G = 9.81
KD = 0.5 * 1.2 * 0.45 * math.pi * R**2 / M          # drag, 1/m
KM = 0.5 * 1.2 * 0.60 * R * math.pi * R**2 / M      # Magnus, dimensionless (a = KM w x v)
# Hollow sphere, I = 2/3 m R^2: effective mass of the contact point tangentially = 2/5 m.
I = 2 / 3 * M * R**2

TABLE_Z, TABLE_L, TABLE_W, NET_H, NET_OVER = 0.76, 2.74, 1.525, 0.1525, 0.1525
HL, HW = TABLE_L / 2, TABLE_W / 2
NET_TOP = TABLE_Z + NET_H

# (normal restitution, friction coefficient, tangential restitution)
TABLE = (0.89, 0.25, 0.0)
RUBBER = (0.78, 1.1, 0.25)    # grippy inverted rubber


@njit(cache=True)
def add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
@njit(cache=True)
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
@njit(cache=True)
def mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
@njit(cache=True)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
@njit(cache=True)
def norm(a): return math.sqrt(dot(a, a))
@njit(cache=True)
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@njit(cache=True)
def accel(v, w):
    k = KD * math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (-k * v[0] + KM * (w[1] * v[2] - w[2] * v[1]),
            -k * v[1] + KM * (w[2] * v[0] - w[0] * v[2]),
            -k * v[2] + KM * (w[0] * v[1] - w[1] * v[0]) - G)


@njit(cache=True)
def fly(p, v, w, dt):
    """One midpoint step."""
    a = accel(v, w)
    vm = (v[0] + a[0] * dt / 2, v[1] + a[1] * dt / 2, v[2] + a[2] * dt / 2)
    a = accel(vm, w)
    return add(p, mul(vm, dt)), add(v, mul(a, dt))


@njit(cache=True)
def bounce(v, w, n, surf_v, surface):
    """Impulse bounce off a surface with unit normal n (toward the ball) moving at surf_v.

    Returns (v, w, impulse on the ball). No-op when the ball is already separating.
    """
    e, mu, et = surface
    rc = mul(n, -R)
    u = sub(add(v, cross(w, rc)), surf_v)       # contact point velocity relative to surface
    un = dot(u, n)
    if un >= 0:
        return v, w, (0.0, 0.0, 0.0)
    jn = -M * (1 + e) * un
    ut = sub(u, mul(n, un))
    jt = mul(ut, -0.4 * M * (1 + et))           # grip ...
    s = norm(jt)
    if s > mu * jn:                             # ... or slip
        jt = mul(jt, mu * jn / s)
    j = add(mul(n, jn), jt)
    return add(v, mul(j, 1 / M)), add(w, mul(cross(rc, j), 1 / I)), j


def on_table(p):
    return abs(p[0]) <= HL and abs(p[1]) <= HW


def table_bounce(p, v, w):
    v, w, _ = bounce(v, w, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), TABLE)
    return (p[0], p[1], TABLE_Z + R), v, w


def predict(p, v, w, t_max=1.6, dt=0.005, max_bounces=2):
    """Trajectory [(t, p, v, w)] and bounces [(t, p)], stopping at the floor / max_bounces.
    Net contact ends the prediction."""
    t, out, hits = 0.0, [(0.0, p, v, w)], []
    while t < t_max:
        q, u = fly(p, v, w, dt)
        t += dt
        if p[0] * q[0] < 0 and q[2] < NET_TOP + R and abs(q[1]) < HW + NET_OVER:
            break
        if u[2] < 0 and q[2] <= TABLE_Z + R < p[2] and on_table(q):
            q, u, w = table_bounce(q, u, w)
            hits.append((t, q))
            out.append((t, q, u, w))
            if len(hits) >= max_bounces:
                break
        else:
            out.append((t, q, u, w))
        if q[2] < R:
            break
        p, v = q, u
    return out, hits
