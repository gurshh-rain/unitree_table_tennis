"""Tune the player's settings all at once: many short drills with random settings, then a fit of each one's effect.
python scripts/tune.py --minutes 12 --out tune.npz [--start tune.json] [--spread 1.0]"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import drill

# name: (usual value, spread, lowest, highest)
SPACE = dict(
    STEP_COST=(2.769, .6, 0, 5), OVER=(0.364, .08, .1, .6), HOME_Y=(0.061, .04, -.05, .2), SWAY=(0.055, .02, .03, .12), SWAY_W=(4, 1.5, 4, 12),
    LATE_COST=(10.192, 4, 0, 30), TRUNK_SWING=(0.21, .15, .02, 1), ANGLE_COST=(6.015, 7, 3, 50), AWKWARD=(10.996, 3, 0, 20), TWIST=(0.572, .15, .3, 1),
    ROLL=(0.325, .1, .15, .5), STRIKE_X=(-1.324, .04, -1.5, -1.28), STRIKE_Z=(1.003, .04, .9, 1.15), TRAVEL=(0.042, .08, 0, .5),
    COMMIT=(0.1, .02, .02, .1), STEP_MAX=(0.157, .03, .1, .25), STEP_LAG=(0.504, .12, .2, .8), CALM=(0.1, .02, .1, .18), REST=(0.359, .1, 0, .5),
    PLANT=(0.4, .1, .1, .6), SET_TIME=(0.1, .04, 0, .2), SHORT_COST=(1.724, 1.5, 0, 8), TURN_COST=(0.187, .1, 0, 1), WRIST_ROOM=(0.067, .06, 0, .3),
    REDIRECT=(0.463, .5, 0, 1), K_ROT=(392.09, 90, 150, 700), D_ROT=(49.986, 14, 20, 110), MAX_LEAN=(0.091, .015, .04, .13),
    BOW=(0.324, .08, .15, .5), LATE=(0.216, .04, .05, .28), W_XY=(0.402, .12, .05, 1), STRETCH=(0.5, .3, .5, 2),
    roam=(0.123, .06, 0, .25), PULL_X=(1.227, .3, .3, 1.6), REACH_X=(0.06, .025, .02, .12), LEAN_IN=(0.075, .02, .04, .12),
    STANCE=(0.189, .03, .12, .28), LUNGE=(0.322, .06, .2, .7), LUNGE_MAX=(0.271, .03, .12, .4), HURRY=(1, .4, 1, 3), PUSH=(7.155, 1.5, 3, 12),
    STEP_T=(0.173, .025, .13, .28), STEP_H=(0.042, .01, .02, .07), STEP_ON=(0.084, .02, .03, .13),
    CROUCH=(0.636, .02, .56, .72), REST_URGENT=(0.15, .07, 0, .4),
    kp_wrist=(1, .8, 1, 3.5), kp_arm=(1.1, .8, 1, 3.5), kp_waist=(2.3, .7, 1, 3), ready_yaw=(1.343, .08, 1.2, 1.58),
    fv_x=(-0.008, .12, -.5, .5), fv_y=(-0.074, .12, -.5, .5), fv_z=(0.084, .12, -.5, .5), fn=(0.023, .012, -.06, .06),
    bv_x=(-0.126, .12, -.5, .5), bv_y=(-0.019, .12, -.5, .5), bv_z=(0.212, .12, -.5, .5), bn=(0.014, .012, -.06, .06))
NAMES = list(SPACE)
MID, SPREAD, LOW, HIGH = np.array([SPACE[k] for k in NAMES], float).T


def apply(x):
    """Put a dict of settings into the player."""
    from ttennis import player as P
    for k, v in x.items():
        if k.isupper():
            setattr(P.Player, k, v)
    g = lambda kp, kd, s: (kp * s, kd * s ** 0.75)
    w, a, t = x["kp_wrist"], x["kp_arm"], x["kp_waist"]
    P.Player.GAINS = {"right_wrist_yaw": g(60, 1.5, w), "right_wrist_pitch": g(60, 1.5, w), "right_wrist_roll": g(200, 5, a),
                      "right_shoulder": g(200, 5, a), "right_elbow": g(200, 5, a), "waist": g(500, 12, t)}
    P.READY[9] = x["ready_yaw"]
    P.Player.ROAM = np.array([[-0.30, -0.50], [x["roam"], 0.50]])
    P.CALIBRATION[False, 1] = (x["fv_x"], x["fv_y"], x["fv_z"]), x["fn"]
    P.CALIBRATION[False, -1] = (x["bv_x"], x["bv_y"], x["bv_z"]), x["bn"]


def trial(job):
    seed, x, secs, policy = job
    from ttennis import ball as B
    real = B.bounce
    apply(dict(zip(NAMES, map(float, x))))
    try:
        rows, falls = drill.play((seed, secs, policy, {}))
    finally:
        B.bounce = real
    a = np.array(rows, float).reshape(-1, 10)
    return np.r_[x, len(a), a[:, 7].sum(), a[:, 8].sum(), falls]


def effects(d, mid, spread, strength=3.0):
    """Per setting: effect of one spread upwards on the score, and its uncertainty."""
    u, n = (d[:, :len(NAMES)] - mid) / spread, d[:, -4]
    y = (d[:, -2] - 2.0 * d[:, -1]) / n                      # share returned; a fall costs double
    A, w = np.c_[u, np.ones(len(u))], n / n.mean()
    H = (A * w[:, None]).T @ A
    b = np.linalg.solve(H + strength * np.diag(np.r_[np.ones(len(NAMES)), 0]), (A * w[:, None]).T @ y)
    s2 = (w * (y - A @ b) ** 2).sum() / max(1, len(y) - A.shape[1])
    return b[:-1], np.sqrt(np.diag(np.linalg.inv(H)) * s2)[:-1], y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--secs", type=float, default=12, help="length of each drill")
    ap.add_argument("--start", help="settings (.json) to search around; default: the usual ones")
    ap.add_argument("--spread", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default=str(drill.ROOT / "policies/tactics.npz"))
    ap.add_argument("--out", required=True, help="where to write the trials (.npz) and improved settings (.json)")
    a = ap.parse_args()
    mid = np.array([json.load(open(a.start))[k] for k in NAMES]) if a.start else MID
    rng, workers = np.random.default_rng(a.seed), 8
    n = int(a.minutes * 60 / (a.secs + 1.5)) * workers
    X = np.clip(mid + a.spread * SPREAD * rng.uniform(-1, 1, (n, len(NAMES))), LOW, HIGH)
    with ProcessPoolExecutor(workers) as ex:
        d = np.array(list(ex.map(trial, [(a.seed * 1000 + i, x, a.secs, a.policy) for i, x in enumerate(X)])))
    np.savez(a.out, d=d, mid=mid)
    b, se, y = effects(d, mid, SPREAD)
    print(f"{len(d)} trials, {int(d[:, -4].sum())} balls: reached {d[:, -3].sum() / d[:, -4].sum():.1%} returned {d[:, -2].sum() / d[:, -4].sum():.1%} falls {d[:, -1].sum() / d[:, -4].sum():.3f}")
    for i in np.argsort(-np.abs(b / se)):
        print(f"  {NAMES[i]:12s} {mid[i]:8.3f}  {100 * b[i]:+.2f}% per {SPREAD[i]:g} (+-{100 * se[i]:.2f})")
    # Move each setting in proportion to how sure its effect is, at most one spread.
    step = np.clip(b / se / 2.5, -1, 1) * (np.abs(b) > 0.7 * se)
    new = np.clip(mid + a.spread * SPREAD * step, LOW, HIGH)
    json.dump(dict(zip(NAMES, map(float, new))), open(Path(a.out).with_suffix(".json"), "w"), indent=1)
