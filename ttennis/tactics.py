"""Shot choice by prediction: compare a few hundred possible shots and play one of the best.

Three small networks, learned from the robots' own games, answer for the current situation and a possible shot:
  land   - will I land it?
  reply  - if it lands, will the opponent return it?
  next   - if they do, will I return that (given where I choose to stand)?
"""
import numpy as np

from .stroke import Shot

# Possible returns: target x, y; height over the net; topspin; sidespin; bat speed limit; stand x, y
LO = np.array([0.70, -0.50, 0.06, -40.0, -50.0, 1.6, -0.25, -0.20])
HI = np.array([1.15, 0.50, 0.15, 130.0, 50.0, 3.2, 0.05, 0.20])
N_TRY = 300
NAMES = ("land", "reply", "next")


def candidates(rng, n, shortest=LO[0], highest=HI[2]):
    """Random possible shots; `shortest` = how close to the net they may land, `highest` = how high over it they may pass, m (the scale of the inputs stays LO..HI)."""
    c = rng.uniform(LO, HI, (n, len(LO)))
    c[:, 0] = rng.uniform(shortest, HI[0], n)
    c[:, 2] = rng.uniform(LO[2], highest, n)
    c[rng.random(n) < 0.4, 6:] = 0.0              # often: just stay in the middle
    return c


def serve(rng):
    """Moderate serves only: they open the rally, they don't win it."""
    return Shot(rng.uniform(0.75, 1.0), rng.uniform(-0.25, 0.25), 0.5, rng.uniform(60, 100), rng.uniform(-20, 20))


def as_shot(c):
    x, y, low, top, side, swing, sx, sy = map(float, c)
    return Shot(x, y, 0.5, top, side, low=low, swing=swing, stand=(sx, sy))


def inputs(f, c):
    """Situation (24 features) and candidate shots -> network inputs."""
    u = (c - LO) / (HI - LO) * 2 - 1
    # Where the target is from the opponent, in the hitter's view: their body, and their feet.
    d1, d2, y = c[:, 1] - f[2] / 5, c[:, 1] + f[20] / 4, c[:, 1]
    geo = np.stack([d1, np.abs(d1), d2, np.abs(d2), y * f[2], y * -f[20], np.abs(y)], 1) / 0.3
    return np.hstack([np.repeat(np.asarray(f, float)[None], len(c), 0), u, geo])


def predict(par, name, x):
    x = x[:, :len(par[name + "_w1"])]              # older tactics have fewer inputs
    h = np.tanh(x @ par[name + "_w1"] + par[name + "_b1"])
    h = np.tanh(h @ par[name + "_w2"] + par[name + "_b2"])
    return 1 / (1 + np.exp(-(h @ par[name + "_w3"] + par[name + "_b3"])[:, 0]))


def opening(x):
    """How far the opponent is out of position: 0 = at their ready spot, 1 = 16 cm or more to one side."""
    off = np.maximum(np.abs(x[:, 2]) / 5, np.abs(x[:, 20]) / 4)       # body, feet
    return np.clip((off - 0.08) / 0.08, 0, 1)


def value(par, x):
    """Worth of each shot. `attack` = worth of an outright winner; a rally that goes on is worth 0.5.
    `pounce` = extra worth of a winner while the opponent is out of position: patient until there is an opening."""
    land, reply, nxt = (predict(par, k, x) for k in NAMES)
    attack = float(par["attack"]) + float(par.get("pounce", 0.0)) * opening(x)
    return land * ((1 - reply) * attack + reply * nxt * 0.5)


def choose(par, match, who):
    rng = match.rng
    if match.serving:
        return serve(rng)
    c = candidates(rng, N_TRY, float(par.get("shortest", LO[0])), float(par.get("highest", HI[2])))
    v = value(par, inputs(match.features(who), c))
    return as_shot(c[np.argmax(v + float(par["vary"]) * rng.gumbel(size=len(v)))])     # near-ties vary, so it's hard to read
