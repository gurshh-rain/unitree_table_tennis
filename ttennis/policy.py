"""Learned tactics: a small Gaussian policy over (target, height, spin, where to stand next, how hard to swing)."""
from pathlib import Path

import numpy as np

from . import tactics
from .stroke import Shot

N_OBS, N_ACT, HID = 24, 8, 64
LO = np.array([0.55, -0.60, 0.36, -120.0, -120.0, -0.40, -0.40])
HI = np.array([1.20, 0.60, 0.64, 220.0, 120.0, 0.08, 0.40])


LOW = (0.05, 0.16)                  # range of heights over the net, m
# Current policies (8 actions): target x, y; height; topspin; sidespin; stand x, y; bat speed limit.
LO8 = np.array([0.70, -0.60, 0.05, -80.0, -80.0, -0.30, -0.30, 1.6])
HI8 = np.array([1.20, 0.60, 0.16, 130.0, 80.0, 0.04, 0.30, 3.4])
# Serves only open the rally: no extreme angles or spins, or nothing else gets learned.
SERVE_LO, SERVE_HI = np.array([0.75, -0.25, 0.0, 30.0, -20.0]), np.array([1.0, 0.25, 1.0, 100.0, 20.0])


def to_shot(a, low=False, serving=False):
    """Unbounded action -> Shot. The third action is the height over the net, or in older policies the flight time."""
    if len(a) == 8:
        x = LO8 + (HI8 - LO8) * 0.5 * (1 + np.tanh(a))
        if serving:
            x[:5] = SERVE_LO + (SERVE_HI - SERVE_LO) * 0.5 * (1 + np.tanh(a[:5]))
        x = x.tolist()
        return Shot(x[0], x[1], 0.5, x[3], x[4], low=x[2], swing=x[7], stand=(x[5], x[6]))
    n = len(a)                          # version 1 policies have no standing position (5 actions)
    x = (LO[:n] + (HI[:n] - LO[:n]) * 0.5 * (1 + np.tanh(a))).tolist()
    net = LOW[0] + (LOW[1] - LOW[0]) * 0.5 * (1 + float(np.tanh(a[2]))) if low else None
    return Shot(*x[:5], low=net, stand=tuple(x[5:]) if n > 5 else None)


def forward(par, x):
    """Numpy policy mean, so the simulation workers don't need torch."""
    h = np.tanh(par["w1"] @ x + par["b1"])
    h = np.tanh(par["w2"] @ h + par["b2"])
    return par["w3"] @ h + par["b3"]


class Chooser:
    """Plugs a policy into Match(choose=...). `params[who]` may be None for the random baseline."""

    def __init__(self, params, sample=False, log=None):
        self.params, self.sample, self.log = params, sample, log

    def __call__(self, match, who):
        from .match import random_shot
        par = self.params[who]
        if par is None:
            return random_shot(match.rng, match.serving)
        if "tactics" in par:
            return tactics.choose(par, match, who)
        x = match.features(who, stale="fresh" not in par)[:par["w1"].shape[1]]      # older policies see fewer features
        a = forward(par, x)
        if self.sample:
            a = a + np.exp(par["logstd"]) * match.rng.normal(size=len(a))
        if self.log is not None:
            self.log.append((who, x, a))
        return to_shot(a, "low" in par, match.serving)


def save(par, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **par)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
