"""The learned action -> shot mapping: target, power, footwork."""
import numpy as np
import pytest

from ttennis import ball as B
from ttennis.policy import N_ACT, to_shot


def test_returns_can_use_both_corners_and_both_paces():
    lo, hi = to_shot(np.full(N_ACT, -9.0), True), to_shot(np.full(N_ACT, 9.0), True)
    assert lo.y == pytest.approx(-0.6) and hi.y == pytest.approx(0.6)
    assert lo.swing < 2.0 and hi.swing > 3.0
    assert lo.stand[0] < -0.2 and lo.stand[1] < -0.2 and hi.stand[1] > 0.2
    assert max(abs(lo.y), abs(hi.y)) < B.HW and hi.x < B.HL      # aimed at the table


def test_serves_stay_moderate():
    for a in (np.full(N_ACT, -9.0), np.full(N_ACT, 9.0)):
        s = to_shot(a, True, serving=True)
        assert abs(s.y) <= 0.25 + 1e-6 and 0.75 - 1e-6 <= s.x <= 1.0 + 1e-6 and abs(s.side) <= 20 + 1e-6


def test_older_policies_still_map():
    assert to_shot(np.zeros(5)).low is None and to_shot(np.zeros(5)).swing is None
    s = to_shot(np.zeros(7), True)
    assert s.low is not None and s.stand is not None and s.swing is None


def test_tactics_aim_with_the_situation():
    """The shipped tactics: shots stay in range, and the choice depends on the ball and the opponent."""
    from pathlib import Path

    from ttennis import tactics as T
    from ttennis.policy import load
    par = load(Path(__file__).resolve().parent.parent / "policies/tactics.npz")
    c = T.candidates(np.random.default_rng(0), 400)
    assert (c >= T.LO - 1e-9).all() and (c <= T.HI + 1e-9).all()
    f = np.zeros(24)
    f[16], f[10] = 1, -0.8                                  # an ordinary ball coming in
    picks = set()
    for ball_y in (-1.2, 0, 1.2):
        for opp in (-0.8, 0.8):
            f[8], f[20], f[2] = ball_y, opp, -opp
            v = T.value(par, T.inputs(f, c))
            assert np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
            picks.add(int(np.argmax(v)))
    assert len(picks) >= 3


def test_tactics_attack_the_open_corner_only_when_there_is_one():
    """With networks that only know 'far from the opponent = harder to return', an opening must decide the corner."""
    from ttennis import tactics as T
    k = 24 + len(T.LO) + 7
    par = dict(attack=np.array(0.46), pounce=np.array(0.4), vary=np.array(0.0))
    for name in T.NAMES:
        w = np.zeros((k, 1))
        if name == "reply":
            w[24 + len(T.LO) + 1] = -0.3            # distance of the target from the opponent's body
        par.update({f"{name}_w1": w, f"{name}_b1": np.zeros(1), f"{name}_w2": np.ones((1, 1)), f"{name}_b2": np.zeros(1),
                    f"{name}_w3": np.full((1, 1), 3.0), f"{name}_b3": np.full(1, 1.5)})
    c = T.candidates(np.random.default_rng(0), T.N_TRY)
    for side in (1, -1):
        f = np.zeros(24)
        assert T.opening(T.inputs(f, c)).max() == 0
        f[2] = side * 0.2 * 5                       # the opponent is 20 cm to one side, in the hitter's view
        x = T.inputs(f, c)
        assert T.opening(x).min() == 1
        assert c[np.argmax(T.value(par, x)), 1] * side < -0.25
