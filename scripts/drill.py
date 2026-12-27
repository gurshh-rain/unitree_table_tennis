"""Receiving drill: after every hit the ball is replaced by a clean shot of known speed, spin and placement.
Reports how often it is reached, and how often the reply would land.
python scripts/drill.py --secs 50 --policy policies/tactics.npz"""
import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

SPEEDS = (4.5, 5.5, 6.5, 7.5, 8.5, 9.5)
WIDE = float(os.environ.get("WIDE", 0.25))      # share of balls into the corners
SHORT = float(os.environ.get("SHORT", 0.5))    # share of slow, short balls, often with backspin: they die near the net
NET = float(os.environ.get("NET", 0))          # share of balls that land 20 to 50 cm from the net
NETWIDE = float(os.environ.get("NETWIDE", 0))  # share of balls that land 25 to 60 cm from the net and run out to a corner


def feed(rng, p, speed):
    """(velocity, spin, target) of a legal shot from p (own frame) at about this speed, or None."""
    from ttennis import ball as B
    from ttennis.stroke import aim
    x, y = rng.uniform(0.6, 1.2), rng.uniform(-0.6, 0.6)
    top, side = rng.uniform(-60, 120), rng.uniform(-40, 40)
    if rng.random() < WIDE:
        y = rng.uniform(0.45, 0.68) * rng.choice((-1, 1))
    if rng.random() < SHORT:
        speed, x, top = rng.uniform(3.4, 5.5), rng.uniform(0.25, 0.7), rng.uniform(-110, 40)
    if NET and rng.random() < NET:
        speed, x, y, top = rng.uniform(3.4, 5.5), rng.uniform(0.2, 0.5), rng.uniform(-0.6, 0.6), rng.uniform(-110, 40)
    if NETWIDE and rng.random() < NETWIDE:
        speed, x, y, top = rng.uniform(3.6, 6), rng.uniform(0.25, 0.6), rng.uniform(0.35, 0.7) * rng.choice((-1, 1)), rng.uniform(-80, 80)
    for _ in range(6):
        w, a, b, best = (0.0, top, side), 0.18, 0.75, None
        for _ in range(8):                       # flight time that gives the speed
            t = 0.5 * (a + b)
            v, clear = aim(p, w, (x, y, B.TABLE_Z + B.R), t)
            a, b = (t, b) if B.norm(v) > speed else (a, t)
        if clear is not None and clear > 0.02:
            return v, w, (x, y)
        top, x = top + 60, min(1.25, x + 0.05)       # too flat: more topspin, deeper
    return None


def lands(p, v, w):
    """Would this ball (own frame) land on the other side?"""
    from ttennis import ball as B
    path, hits = B.predict(p, v, w)
    return bool(hits) and hits[0][1][0] > 0 and path[-1][1][0] > 0


def play(job):
    seed, secs, policy, settings = job
    from ttennis import ball as B
    from ttennis import match as mm
    from ttennis.player import Player
    from ttennis.policy import Chooser, load
    for k, v in settings.items():
        setattr(Player, k, v)
    choose = Chooser([load(policy)] * 2) if policy else None
    m, rng, rows, now = mm.Match(seed=seed, choose=choose), np.random.default_rng(seed), [], {}
    real = B.bounce

    def bounce(v, w, n, surf, props):
        out = real(v, w, n, surf, props)
        if props is not B.RUBBER or out[2] == (0.0, 0.0, 0.0) or m.winner is not None or m.serving:
            return out
        i = 0 if m.p[0] < 0 else 1
        if i != m.hitter or m.bounces == 0:
            return out
        c = m.players[i].canon
        m.natural = c(out[0]), c(out[1])          # the player's own shot, before it is replaced
        if now:
            rows.append((*now["row"], 1, lands(c(m.p), c(out[0]), c(out[1])), m.players[i].face))
            now.clear()
        f = feed(rng, c(m.p), rng.choice(SPEEDS) + rng.uniform(-0.5, 0.5))
        if f is None:
            return out
        path, _ = B.predict(c(m.p), f[0], f[1])
        at = next(((t, q[1], q[2]) for t, q, *_ in path if q[0] > 1.4), (0, 0, 0))
        now["row"] = (B.norm(f[0]), f[2][0], -f[2][1], f[1][1], at[0], -at[1], at[2])
        return c(f[0]), c(f[1]), out[2]

    mm.B.bounce = bounce
    t0, n = time.monotonic(), 0
    falls = 0
    while time.monotonic() - t0 < secs:
        now.clear()
        falls += len(m.play_point(n % 2)["falls"])
        n += 1
        if now:
            rows.append((*now["row"], 0, 0, 0))
    return rows, falls


def table(a):
    g = lambda s: f"{a[s, 7].mean():4.0%}/{a[s, 8].mean():4.0%} ({s.sum():3d})" if s.sum() > 9 else "      -        "
    for name, i, edges in (("speed m/s", 0, (3, 4, 5, 6, 7, 8, 9, 10.5)), ("time to arrive s", 4, (.2, .35, .4, .45, .5, .6, .9)),
                           ("side (+ backhand) m", 5, (-1.3, -.7, -.45, -.2, 0, .2, .45, .7, 1.3)),
                           ("depth m", 1, (.2, .35, .5, .65, .8, 1, 1.4)), ("height at arrival m", 6, (.5, .85, .95, 1.05, 1.5)),
                           ("spin rad/s", 3, (-120, -60, -20, 40, 100, 160, 500))):
        print(f"{name:20s}", "  ".join(f"{l:g}..{h:g} {g((a[:, i] >= l) & (a[:, i] < h))}" for l, h in zip(edges[:-1], edges[1:])))


def run(settings, secs, seed, policy, workers=8):
    """Every combination of the settings, shared over the workers."""
    C = [dict(zip(settings, v)) for v in itertools.product(*settings.values())]
    C = C * max(1, workers // len(C))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(play, [(seed + i, secs, policy, c) for i, c in enumerate(C)]))
    line = lambda name, k: (lambda a, f: print(
        f"{name:22s} n {len(a):5d} reached {a[:, 7].mean():.1%} returned {a[:, 8].mean():.1%} (fast 7.5+: "
        f"{a[a[:, 0] > 7.5, 7].mean():.0%}/{a[a[:, 0] > 7.5, 8].mean():.0%}) falls {f / len(a):.3f}", flush=True))(
        np.array(sum((out[i][0] for i in k), []), float), sum(out[i][1] for i in k))
    line("all", range(len(C)))
    for key, vals in settings.items():
        for v in vals:
            line(f"{key}={v}", [i for i, c in enumerate(C) if c[key] == v])
    return np.array(sum((o[0] for o in out), []), float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default=str(ROOT / "policies/tactics.npz"))
    ap.add_argument("--set", default="dict()", help='player settings to compare, e.g. "dict(REST=(0,.25))"')
    a = ap.parse_args()
    table(run(eval(a.set), a.secs, a.seed, a.policy))
