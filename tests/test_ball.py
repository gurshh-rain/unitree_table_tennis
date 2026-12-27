import math

import pytest

from ttennis import ball as B
from ttennis.stroke import Shot, fly_to, solve


def land(p, v, w):
    return B.predict(p, v, w, max_bounces=1)[1][0]


def test_topspin_dips_and_backspin_floats():
    p, v = (-1.4, 0, 1.0), (4.2, 0, 2.0)
    top, flat, back = (land(p, v, (0, w, 0))[1][0] for w in (100, 0, -100))
    assert top < flat - 0.1 and back > flat + 0.1


def test_sidespin_curves():
    p, v = (-1.4, 0, 1.0), (5.0, 0, 1.6)
    assert land(p, v, (0, 0, 150))[1][1] > 0.05 and land(p, v, (0, 0, -150))[1][1] < -0.05


def test_topspin_kicks_forward_off_table():
    v = (4.0, 0, -3.0)
    fast = B.table_bounce((0.5, 0, 0.78), v, (0, 300, 0))[1][0]
    slow = B.table_bounce((0.5, 0, 0.78), v, (0, -300, 0))[1][0]
    assert fast > slow + 0.5


def test_itf_bounce_height():
    # ITF: dropped from 30 cm above steel, 24-26 cm back up; tables are about 23 cm.
    v = B.table_bounce((0.5, 0, 0.78), (0, 0, -math.sqrt(2 * B.G * 0.3)), (0, 0, 0))[1][2]
    assert 0.22 < v * v / (2 * B.G) < 0.26


def test_bounce_never_adds_energy():
    def energy(v, w): return 0.5 * B.M * B.dot(v, v) + 0.5 * B.I * B.dot(w, w)
    for w in ((0, 200, 0), (150, -300, 80)):
        for surf in (B.TABLE, B.RUBBER):
            v = (3.0, 1.0, -4.0)
            v2, w2, _ = B.bounce(v, w, (0, 0, 1.0), (0, 0, 0), surf)
            assert energy(v2, w2) <= energy(v, w) + 1e-9


@pytest.mark.parametrize("top,side", [(100, 0), (-60, 0), (40, 60), (0, 0)])
@pytest.mark.parametrize("w_in", [(0, 0, 0), (0, -120, 0), (0, 80, 40)])
def test_solver_round_trip(top, side, w_in):
    """Applying the solved bat motion through the forward physics gives the asked-for shot."""
    p, v_in = (-1.45, 0.1, 1.0), (-3.5, 0.2, 0.3)
    k = solve(p, v_in, w_in, Shot(0.9, 0.3, 0.5, top, side), v_max=50)
    v, w, _ = B.bounce(v_in, w_in, k.n, k.v, B.RUBBER)
    assert B.norm(B.sub(v, k.v_out)) < 0.02 and B.norm(B.sub(w, k.w_out)) < 0.5
    q = land(p, v, w)[1]
    assert abs(q[0] - 0.9) < 0.08 and abs(q[1] - 0.3) < 0.05
    assert abs(w[1] - top) < 40


def test_serve_bounces_on_both_sides():
    k = solve((-1.5, -0.2, 1.0), (0, 0, -1.5), (0, 0, 0), Shot(0.8, 0.2, top=30), serve=True)
    hits = B.predict(k.p, k.v_out, k.w_out)[1]
    assert len(hits) == 2 and hits[0][1][0] < 0 < hits[1][1][0]


@pytest.mark.parametrize("low", [0.05, 0.10, 0.16])
@pytest.mark.parametrize("top", [-60, 0, 120])
def test_low_shot_passes_the_net_at_the_height_asked_for(low, top):
    p = (-1.4, 0.1, 1.0)
    k = solve(p, (-3.0, 0, 0.3), (0, -50, 0), Shot(0.9, 0.2, top=top, low=low), v_max=50)
    q, clear = fly_to(p, k.v_out, k.w_out, 0.6)
    assert abs(clear - low) < 0.012
    x, y, _ = land(p, k.v_out, k.w_out)[1]
    assert abs(x - 0.9) < 0.08 and abs(y - 0.2) < 0.05
