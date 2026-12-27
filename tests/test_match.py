"""Rules and whole-system checks."""
import numpy as np
import pytest

from ttennis.match import Match, random_shot


@pytest.fixture(scope="module")
def match():
    return Match(seed=3)


def fresh(m, last, bounces=0, serve_leg=False):
    m.winner = m.reason = None
    m.t, m.server, m.last, m.bounces, m.own_bounce, m.net = 1.0, last, last, bounces, serve_leg, False
    m.shots = [dict(serve=False)]


@pytest.mark.parametrize("last,events,winner,reason", [
    (0, ["b1", "b1"], 0, "not returned"),
    (0, ["b1", "floor"], 0, "not returned"),
    (0, ["floor"], 1, "out"),
    (1, ["b1"], 0, "short"),
])
def test_rules(match, last, events, winner, reason):
    fresh(match, last)
    for e in events:
        match._on_floor() if e == "floor" else match._on_bounce(int(e[1]), (0.8 * (1 if e[1] == "1" else -1), 0, 0.78))
    assert (match.winner, match.reason) == (winner, reason)


def test_serve_must_bounce_on_own_side(match):
    fresh(match, 0, serve_leg=True)
    match._on_bounce(1, (0.8, 0, 0.78))
    assert match.winner == 1 and match.reason == "bad serve"


def test_robots_stand_still(match):
    """Both G1s hold their balance for a while with nothing attached to the world."""
    import mujoco
    m = match
    mujoco.mj_resetData(m.m, m.d)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    for i in range(1500):
        for p in m.players:
            p.control(i * m.dt, m.dt)
        mujoco.mj_step(m.m, m.d)
    assert all(abs(p.pelvis()[0][2] - p.CROUCH) < 0.03 for p in m.players)


def test_rallies_happen_and_spin_comes_from_the_bat():
    m = Match(seed=0)
    pts = [m.play_point(i % 2) for i in range(8)]
    shots = [s for r in pts for s in r["shots"]]
    assert max(len(r["shots"]) for r in pts) >= 3
    assert max(abs(s["w"][1]) for s in shots) > 50
    lim = m.m.actuator_forcerange[:, 1]
    assert np.all(np.abs(m.d.actuator_force) <= lim + 1e-6)


def test_serve_must_run_off_the_end(match):
    fresh(match, last=0, serve_leg=True)
    match.shots = [dict(serve=True, player=0, ok=False, land=None, net=0.1)]
    for side, x in ((0, -0.5), (1, 0.5), (1, 1.1)):
        match._on_bounce(side, (x, 0.0, 0.78))
    assert match.winner == 1 and match.reason == "short serve"


def test_players_see_the_ball_coming_at_them():
    seen = []

    def choose(m, who):
        if not m.serving:
            f = m.features(who)
            seen.append((f[10], f[9] / 3 + 1, f[16]))          # speed towards me, height at the strike plane, bounces
        return random_shot(m.rng, m.serving)
    m = Match(seed=5, choose=choose)
    for i in range(3):
        m.play_point(i % 2)
    vx, z, hit = np.array(seen).T
    assert len(seen) > 3 and np.mean(vx < 0) > 0.9 and np.mean(hit) > 0.7 and np.median(z) > 0.8
