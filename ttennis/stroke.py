"""Shot solver: from "land there, this fast, with this spin" to a bat pose and velocity.

Everything is in the hitter's own frame: they stand at -x and hit toward +x.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import ball as B
from .model import BLADE_T


BOUNCE = B.bounce            # the plain physics, even if a drill swaps balls
EASE = True                 # raise a shot that would need too fast a swing
SERVE_DEEP = 1.0                              # deepest serve target, m from the net
SERVE_FIRST, SERVE_MARGIN = -0.5, 0.05     # first bounce (m from the net) and least net clearance


@dataclass
class Shot:
    x: float = 0.95        # landing point on the far side, m from the net
    y: float = 0.0
    time: float = 0.48     # flight time to the bounce, s (smaller = harder)
    top: float = 100.0     # rad/s, + topspin, - backspin
    side: float = 0.0      # rad/s about +z
    low: float | None = None     # height over the net to aim for, m; sets the pace in place of `time`
    swing: float | None = None   # fastest bat speed allowed, m/s: high = hit hard, low = play it safe
    stand: tuple | None = None   # where to stand after the stroke, (x, y) from the start position, m


@dataclass
class Strike:
    p: tuple               # ball centre at contact
    n: tuple               # bat normal, bat -> ball
    v: tuple               # bat velocity
    v_out: tuple
    w_out: tuple
    blade: tuple           # blade centre


def fly_to(p, v, w, t, dt=0.01):
    """Position after t, and height above the net tape when crossing x = 0 (None if it doesn't)."""
    n = max(1, round(t / dt))
    h, clear = t / n, None
    for _ in range(n):
        q, v = B.fly(p, v, w, h)
        if p[0] < 0 <= q[0]:
            f = -p[0] / (q[0] - p[0])
            clear = p[2] + f * (q[2] - p[2]) - B.NET_TOP - B.R
        p = q
    return p, clear


def aim(p, w, target, t, v=None):
    """Launch velocity that puts the ball at target after t."""
    v = v or ((target[0] - p[0]) / t, (target[1] - p[1]) / t, (target[2] - p[2]) / t + 0.5 * B.G * t)
    clear = None
    for _ in range(7):
        q, clear = fly_to(p, v, w, t)
        e = B.sub(target, q)
        v = B.add(v, B.mul(e, 1 / t))
        if B.norm(e) < 1e-3:
            break
    return v, clear


def aim_over_net(p, w, x, y, t, margin=0.04):
    """As aim(), slowing the shot down until it clears the net."""
    for _ in range(14):
        v, clear = aim(p, w, (x, y, B.TABLE_Z + B.R), t)
        if p[0] >= 0 or (clear is not None and clear > margin):
            break
        t += 0.03
    return v


def aim_low(p, w, x, y, low, fastest=0.24, slowest=0.75):
    """The flattest (so fastest) shot that lands at (x, y) and passes `low` above the net."""
    a, b, t, best = fastest, slowest, 0.38, None
    for _ in range(9):
        v, clear = aim(p, w, (x, y, B.TABLE_Z + B.R), t)
        if clear is None:                       # struck beyond the net: height doesn't matter
            return v
        best = v
        if abs(clear - low) < 0.004 or b - a < 0.004:
            break
        a, b = (t, b) if clear < low else (a, t)
        # Clearance grows roughly with the square of the flight time.
        guess = math.sqrt(max(1e-3, t * t + (low - clear) / 1.15))
        t = guess if a < guess < b else 0.5 * (a + b)
    return best


def aim_serve(p, w, x, y, first=None, margin=None, warm=None):
    """Launch velocity for a serve: own side first (near x=first), then (x, y).

    Returns the slowest solution that clears the net."""
    if first is None:                   # bounce close to the net for a low serve, further back if it wouldn't clear
        for first in (SERVE_FIRST, SERVE_FIRST - 0.12, SERVE_FIRST - 0.24, SERVE_FIRST - 0.36):
            v, off = _aim_serve(p, w, x, y, first, margin, warm)
            if off < 0.6:
                break
        return v
    return _aim_serve(p, w, x, y, first, margin, warm)[0]


def _aim_serve(p, w, x, y, first, margin, warm):
    """(launch velocity, how badly it misses the target or the net clearance)"""
    margin = SERVE_MARGIN if margin is None else margin
    def land(v):
        """(x2, y2, x1) and net clearance, ignoring the net itself."""
        q, u, s, own, clear = p, tuple(v), w, None, -1.0
        for _ in range(300):
            q2, u = B.fly(q, u, s, 0.005)
            if q[0] < 0 <= q2[0]:
                clear = q2[2] - B.NET_TOP - B.R
            if u[2] < 0 and q2[2] <= B.TABLE_Z + B.R:
                if own is not None or q2[0] > 0:
                    q = q2
                    break
                own = q2[0]
                q2, u, s = B.table_bounce(q2, u, s)
            q = q2
        return np.array([q[0], q[1], q[0] if own is None else own]), clear

    best, best_c = None, 1e9
    want = np.array([x, y, first])
    starts = [np.array(warm)] if warm else [np.array([3.3, (y - p[1]) / 0.75, vz]) for vz in (0.0, -0.8, 0.8)]
    for v in starts:
        for _ in range(3 if warm else 8):
            got, clear = land(v)
            e = want - got
            c = 3 * abs(e[0]) + 3 * abs(e[1]) + abs(e[2]) + 40 * max(0.0, margin - clear) + 0.1 * np.linalg.norm(v)
            if c < best_c:
                best, best_c = v.copy(), c
                off = 3 * abs(e[0]) + 3 * abs(e[1]) + 40 * max(0.0, 0.6 * margin - clear)
            if np.linalg.norm(e) < 0.02:
                break
            jac = np.stack([(land(v + d)[0] - got) / 0.05 for d in 0.05 * np.eye(3)], 1)
            v = v + np.clip(np.linalg.lstsq(jac, e, rcond=0.05)[0], -0.6, 0.6)
    return tuple(float(a) for a in best), off


def solve(p, v_in, w_in, shot: Shot, v_max=5.0, serve=False, warm=None):
    """Invert the bat impact. Spin is cut back until the bat speed is within v_max."""
    e, mu, et = B.RUBBER
    max_sin = math.sin(math.atan(0.85 * mu))
    scale, low = 1.0, shot.low
    for _ in range(9 if EASE and not serve and low is not None else 6):
        want = (0.0, shot.top * scale, shot.side * scale)
        w_out = want
        for _ in range(4):
            v_out = (aim_serve(p, w_out, min(shot.x, SERVE_DEEP), shot.y, warm=warm) if serve
                     else aim_low(p, w_out, shot.x, shot.y, low) if low is not None
                     else aim_over_net(p, w_out, shot.x, shot.y, shot.time))
            dv = B.sub(v_out, v_in)
            mag = B.norm(dv)
            jh = B.mul(dv, 1 / mag)
            dw = B.sub(want, w_in)
            dw = B.sub(dw, B.mul(jh, B.dot(dw, jh)))
            size = B.norm(dw)
            axis = B.mul(dw, 1 / size) if size > 1e-6 else (0.0, 0.0, 0.0)
            s = min(size * B.I / (B.R * B.M * mag), max_sin)
            n = B.add(B.mul(jh, math.sqrt(1 - s * s)), B.mul(B.cross(axis, jh), s))
            new = B.add(w_in, B.mul(axis, s * mag * B.M * B.R / B.I))
            done = B.norm(B.sub(new, w_out)) < 1.0
            w_out = new
            if done or serve:
                break
        jn = B.dot(dv, n)
        jt = B.sub(dv, B.mul(n, jn))
        un, ut = -jn / (1 + e), B.mul(jt, -1 / (0.4 * (1 + et)))
        contact = B.add(v_in, B.cross(w_in, B.mul(n, -B.R)))
        bat = B.sub(contact, B.add(B.mul(n, un), ut))
        if B.norm(bat) <= v_max:
            break
        if scale == 0.0:
            if not (EASE and not serve and low is not None):
                break
            low += 0.03                     # still too fast without spin: play it a little higher and slower
        scale = scale * 0.75 if scale > 0.3 else 0.0
    return Strike(p, n, bat, v_out, w_out, B.sub(p, B.mul(n, B.R + BLADE_T)))


def redirect(k, v_in, w_in, n, most=1.0):
    """Bat velocity that gives strike k's ball velocity although the bat faces n instead of k.n."""
    n = np.asarray(n) / np.linalg.norm(n)
    nt, want, start = tuple(map(float, n)), np.array(k.v_out), np.array(k.v, float)
    v = start.copy()
    out = lambda a: np.array(BOUNCE(v_in, w_in, nt, tuple(map(float, a)), B.RUBBER)[0])
    for _ in range(4):
        y = out(v)
        if np.linalg.norm(want - y) < 0.02:
            break
        J = np.stack([(out(v + d) - y) / 0.05 for d in 0.05 * np.eye(3)], 1)
        v = v + np.linalg.solve(J.T @ J + 0.02 * np.eye(3), J.T @ (want - y) + 0.02 * (start - v))
        d = v - start
        v = start + d * min(1.0, most / (np.linalg.norm(d) + 1e-9))
    return v
