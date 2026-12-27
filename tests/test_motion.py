"""Arms stay out of the body, and the robots can side step without falling."""
import mujoco
import numpy as np
import pytest

from ttennis import player as P
from ttennis.match import Match
from ttennis.stroke import Shot
from ttennis.player import STAND_X

ARM = ["right_elbow_link", "right_wrist_pitch_link", "right_wrist_yaw_link"]
BODY = ["torso_link", "pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "left_elbow_link"]


def arm_gap(match, name):
    """Smallest mesh distance between the hitting arm (with bat) and the body; < 0 means clipping."""
    m = match.m

    def geoms(body):
        i = m.body(f"{name}_{body}").id
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] == i and int(m.geom_type[g]) in (5, 6, 7)]
    return min(mujoco.mj_geomDistance(m, match.d, g, h, 0.05, None)
               for a in ARM for b in BODY for g in geoms(a) for h in geoms(b))


def test_gap_check_detects_clipping():
    m = Match(seed=0)
    p = m.players[0]
    m.d.qpos[p.q0 + 7 + p.arm] = [0, 0, 0, 0.3, 0.5, 1.2, -0.8, 0, 0, 0]
    mujoco.mj_forward(m.m, m.d)
    assert arm_gap(m, "a") < -0.05


def test_rest_poses_are_clear():
    p = Match(seed=0).players[0]
    for q in (P.READY, P.FORE, P.BACK):
        assert p._clearance(q)[0] > 0.01


def test_arms_rarely_clip_in_play():
    m, gaps = Match(seed=4), []

    def step(mm):
        if round(mm.t / mm.dt) % 25 == 0 and mm.winner is None:
            gaps.extend(arm_gap(mm, n) for n in "ab")
    m.on_step = step
    for i in range(6):
        m.play_point(i % 2)
    assert np.mean(np.array(gaps) < -0.004) < 0.03


@pytest.mark.parametrize("goal", [(0, 0.16), (0, -0.3), (-0.3, 0), (0.08, 0), (-0.25, 0.25), (-0.25, -0.25)])
def test_step_in_any_direction(goal):
    m = Match(seed=0)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    p, lift = m.players[0], 0.0
    p.home = np.add(goal, (0, p.HOME_Y))                    # goals are measured from the ready position
    feet = lambda: np.mean([m.d.xpos[f][:2] for f in p.wfeet], axis=0)
    start = feet()
    for i in range(2000):                                   # 4 s: moving back is slow, weight goes first
        for q in m.players:
            q.control(i * m.dt, m.dt)
        mujoco.mj_step(m.m, m.d)
        lift = max(lift, *(m.d.xpos[f][2] for f in p.wfeet))
    assert lift > 0.055                                     # a foot really left the floor (rests at 0.037)
    assert np.abs(feet() - start - goal).max() < 0.10
    assert p.pelvis()[0][2] > p.CROUCH - 0.05


@pytest.mark.parametrize("goal", [(0.2, 0), (0.2, 0.1), (0.2, -0.1)])
def test_quick_step_in_to_a_short_ball(goal):
    """The body gets well forward in 0.6 s, and the robot stays up, also on the way back."""
    m = Match(seed=0)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    p, start = m.players[0], m.players[0].pelvis()[0][0]
    for i in range(2000):
        t = i * m.dt
        if i == 250:
            p.home, p.arrived, p.long = p.mid + goal, False, p.LUNGE_MAX
            p._hurry(t)
        if i == 550:
            assert p.pelvis()[0][0] - start > 0.11
        if i == 750:
            p.recover(t)
        for q in m.players:
            q.control(t, m.dt)
        mujoco.mj_step(m.m, m.d)
        assert p.pelvis()[0][2] > p.CROUCH - 0.08


@pytest.mark.parametrize("dy", [0.16, -0.16, 0.27, -0.27])
def test_side_step_goes_as_far_as_the_planner_expects(dy):
    m = Match(seed=0)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    p = m.players[0]
    for i in range(550):
        t = i * m.dt
        if i == 250:
            p.home, p.arrived, p.long, p.sway_to = p.mid + (0, dy), False, p.LUNGE_MAX, np.sign(dy) * p.SWAY
            start, way = p.pelvis()[0][1], dy + p.sway_to
            p._hurry(t)
            guess = {j: start + p._sided(t, (j - 250) * m.dt, way) * way for j in (400, 450, 500, 549)}
        if i > 250 and i in guess:
            assert abs(p.pelvis()[0][1] - guess[i]) < 0.06
        for q in m.players:
            q.control(t, m.dt)
        mujoco.mj_step(m.m, m.d)


@pytest.mark.parametrize("dy", [0.54, -0.54])
def test_two_lunges_in_a_row(dy):
    """Far to the side in one second without a pause, as the planner expects, and still on its feet afterwards."""
    m = Match(seed=0)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    p = m.players[0]
    for i in range(1700):
        t = i * m.dt
        if i == 250:
            p.home, p.arrived, p.long, p.sway_to = p.mid + (0, dy), False, p.LUNGE_MAX, np.sign(dy) * p.SWAY
            start, way = p.pelvis()[0][1], dy + p.sway_to
            p._hurry(t)
            guess = start + p._sided(t, 1.0, way) * way
        if i == 750:
            assert abs(p.pelvis()[0][1] - start) > 0.45 and abs(p.pelvis()[0][1] - guess) < 0.08
            p.recover(t)
        for q in m.players:
            q.control(t, m.dt)
        mujoco.mj_step(m.m, m.d)
        assert p.pelvis()[0][2] > p.CROUCH - 0.08


def test_planner_sees_a_net_ball_coming():
    """The planner's own check: a bat tilted 8 degrees too far down, or coming through too slowly, sends the ball lower over the net."""
    from ttennis.stroke import Shot, solve
    p = Match(seed=0).players[0]
    q, v, w = (-1.3, 0.0, 1.0), (-3.0, 0.0, 0.3), (0.0, -80.0, 0.0)
    k = solve(q, v, w, Shot(0.95, 0.0, 0.5, 30.0, 0.0, low=0.12))
    n, bat, a = np.array(k.n), np.array(k.v), np.radians(-8)
    down = np.array([n[0] * np.cos(a) - n[2] * np.sin(a), n[1], n[0] * np.sin(a) + n[2] * np.cos(a)])
    good = p._over_net(q, v, w, bat, n)
    assert abs(good - 0.12) < 0.03
    assert p._over_net(q, v, w, bat, down) < good - 0.05
    assert p._over_net(q, v, w, 0.6 * bat, n) < good - 0.05


def test_arm_solver_does_not_blow_up_near_full_stretch():
    """Re-solving from a good answer after a tiny change must stay close to it."""
    m = Match(seed=0)
    p, rng = m.players[0], np.random.default_rng(3)
    body, up = np.array([-STAND_X, 0, p.CROUCH]), np.array([1.0, 0, 0, 0])
    for face in (1, -1):
        lib = p._pose_library(face)
        far = lib[np.argsort(-np.linalg.norm(lib[:, :3], axis=1))[:60]]          # the most stretched poses
        for row in far:
            blade = row[:3] + body + rng.normal(0, 0.01, 3)
            _, ep, _ = p._arm_ik(row[6:], blade, row[3:6], face, body, up, 12)
            assert ep < 0.05


@pytest.mark.parametrize("side", [1, -1])
def test_goes_for_a_ball_out_of_reach(side):
    """A ball far too wide can't be hit, but the robot must still move towards it, and stay up."""
    m = Match(seed=0)
    for p in m.players:
        p.reset()
    mujoco.mj_forward(m.m, m.d)
    p, t0 = m.players[0], 0.3
    shot = Shot(low=0.1)
    start = p.pelvis()[0][1]
    ball, v = np.array([1.3, -0.5 * side, 1.0]), np.array([-5.0, side * 3.0, 1.2])     # bounces on the table, then runs off its side
    for i in range(700):
        t = i * m.dt
        if t >= t0 and i % 20 == 0 and t < t0 + 0.4:
            u = t - t0
            now = ball + v * u + (0, 0, -4.9 * u * u)
            p.plan(t, (tuple(now), tuple(v - (0, 0, 9.81 * u)), (0.0, 0.0, 0.0)), shot)
        for q in m.players:
            q.control(t, m.dt)
        mujoco.mj_step(m.m, m.d)
        if i == 500:
            moved = side * (p.pelvis()[0][1] - start)
    assert moved > 0.08
    assert p.pelvis()[0][2] > p.CROUCH - 0.08
