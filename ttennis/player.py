"""One G1: predicts the ball, picks a strike point, plans the swing and keeps its balance.

Works in the player's own frame (standing at -x, facing +x). For player b that is the
world rotated by 180 degrees about z.
"""
import math
from dataclasses import replace

import mujoco
import numpy as np

from . import ball as B
from .fast import evaluate, gaps, ground_forces, solve_sym
from .model import BLADE_POS, STANCE, STAND_X, robot_only
from .stroke import BOUNCE, Shot, redirect, solve

ARM = ["waist_yaw", "waist_roll", "waist_pitch", "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
       "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
FORE = np.array([0.06, -0.09, 0.11, -0.98, -0.09, -0.43, 0.67, -0.44, 0.04, -1.49])
BACK = np.array([-0.02, -0.01, 0.08, -1.38, -0.21, 0.08, 0.98, 0.35, 0.18, 1.37])
READY = np.array([-0.01, 0.04, 0.12, -1.27, -0.59, 0.21, 0.85, 0.57, 0.19, 1.343])
EYE6 = np.eye(6)
QD_MAX = np.array([6, 3, 3, 25, 25, 25, 25, 25, 20, 20.0])

IK_W = np.array([0.5, 0.15, 0.15] + [1.0] * 7)          # arm first, waist when needed
IK_REST = np.array([0.1, 0.4, 0.4] + [0.1] * 7)

# Measured mean shortfall of the real swing, added to the command: (serve, face) -> bat velocity
# offset (m/s) and normal tilt offset (z). Refit if the gains, the arm or the swing change.
CALIBRATION = {(True, -1): ((0.206, 0.025, 0.019), -0.001), (True, 1): ((0.364, -0.199, 0.03), 0.0005),
               (False, -1): ((-0.126, -0.019, 0.212), 0.014), (False, 1): ((-0.008, -0.074, 0.084), 0.023)}


def quintic(q0, v0, a0, q1, v1, T):
    """Coefficients (7, n), ending with zero acceleration."""
    T = max(T, 1e-3)
    d = q1 - q0 - v0 * T - a0 * T * T / 2
    dv = v1 - v0 - a0 * T
    da = -a0
    return np.stack([q0, v0, a0 / 2, (20 * d - 8 * dv * T + da * T * T) / (2 * T**3),
                     (-30 * d + 14 * dv * T - 2 * da * T * T) / (2 * T**4),
                     (12 * d - 6 * dv * T + da * T * T) / (2 * T**5), 0 * q0])


def cross(a, b):
    """np.cross for single 3-vectors, without its overhead."""
    (a0, a1, a2), (b0, b1, b2) = a, b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def bump(T):
    """Coefficients (7,) of 64 s^3 (1-s)^3, s = t/T: a detour that leaves both ends untouched."""
    return 64 * np.array([0, 0, 0, 1 / T**3, -3 / T**4, 3 / T**5, -1 / T**6])


# Rough shapes for self-collision: right-arm spheres (body, offset, radius) against body
# capsules (body, end, end, radius). MuJoCo's mesh contacts are the backstop.
ARM_BALLS = [("right_elbow_link", (0.0, 0, -0.01), 0.045), ("right_elbow_link", (0.07, 0, -0.01), 0.040),
             ("right_wrist_pitch_link", (0.0, 0, 0), 0.040), ("right_wrist_yaw_link", (0.03, 0, 0), 0.042),
             ("right_wrist_yaw_link", (0.10, 0, 0), 0.050), ("right_wrist_yaw_link", (0.20, 0, 0), 0.045),
             ("right_wrist_yaw_link", (0.29, 0, 0), 0.045)]
TRUNK = [("torso_link", (0.0, 0.045, 0.02), (0.0, 0.05, 0.25), 0.095),
         ("torso_link", (0.0, -0.045, 0.02), (0.0, -0.05, 0.25), 0.095),
         ("torso_link", (0.01, 0, 0.34), (0.01, 0, 0.44), 0.085),
         ("pelvis", (0.0, 0.03, -0.05), (0.0, -0.03, -0.05), 0.090),
         ("left_hip_yaw_link", (0, 0, 0.05), (-0.05, 0, -0.15), 0.075),
         ("right_hip_yaw_link", (0, 0, 0.05), (-0.05, 0, -0.15), 0.075),
         ("left_elbow_link", (0, 0, 0), (0.22, 0, 0), 0.050)]
MARGIN = 0.025


def quat_rot_inv(q, v):
    c, out = np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(c, q)
    mujoco.mju_rotVecQuat(out, v, c)
    return out


class Player:
    # Balance: task weights (horizontal force, moment), trunk stiffness/damping, recoil feed-forward.
    W_XY, W_ROT, K_ROT, D_ROT, RECOIL = 0.402, 1.0, 392.09, 49.986, 0.0
    LEFT_ELBOW = 0.0
    STEP_COST = 2.769      # how much better a stroke must be to be worth a step
    BOW, OVER = 0.324, 0.364   # waist forward limit, rad; furthest reach past the usual strike point, m
    HOME_Y = 0.061        # ready position, this far to the backhand side of the middle, m
    SWAY = 0.055          # how far the pelvis may shift sideways over planted feet, m
    SEEDS = 3            # other starting poses to try when the arm solver gets stuck
    SWAY_W = 4         # how briskly it shifts, rad/s
    REAL_BODY, STEP_LAG = True, 0.504   # plan with the body's real speed; time a step takes to carry the body, s
    Z_TOP = 1.30         # highest contact, m
    LATE_COST = 10.192      # cost per m of taking the ball late (beside the body), and of letting it drop fast
    TRUNK_SWING = 0.21   # share of the stroke given to the waist: its recoil twists the whole body
    WANDER = 0.0         # how far towards the position the tactics ask for to go between shots (1 = all the way)
    POWER, DEEP = 10.0, -0.12   # after a ball faster than this (m/s), wait this far back (negative = away from the table), m
    REDIRECT = 0.463       # share of re-aiming when the arm can't reach the ideal bat angle
    # Stiffer than the model's own gains, inside the same torque limits: joint -> (kp, kd)
    GAINS = {"right_wrist_yaw": (60.0, 1.5), "right_wrist_pitch": (60.0, 1.5), "right_wrist_roll": (220.1, 5.37),
             "right_shoulder": (220.1, 5.37), "right_elbow": (220.1, 5.37), "waist": (1150.0, 22.41)}
    SHORT_COST = 1.724     # cost per m/s of bat speed the arm can't deliver
    TURN_COST = 0.187      # cost per rad/s of the bat turning at contact (its angle then depends on the timing)
    WRIST_ROOM = 0.067     # keep the wrist this far from its limit at contact, rad
    STRETCH = 0.5        # longer (>1) or shorter wind-ups
    STANCE = 0.189      # half the distance between the feet, m: wider pushes off harder sideways
    PUSH = 7.155           # hardest the ground may push the body, m/s^2
    REST_URGENT = 0.15   # urgent steps only wait this long after a stroke, s
    CROUCH = 0.636        # pelvis height, m: standing taller, the leg can't reach the floor at the end of a lunge
    CHASE = True         # no stroke within reach: go for the ball anyway, with the feet and the arm
    LUNGE = 0.322          # shortest time to contact, s, for a one-foot step that is hit before the other foot follows
    LUNGE_MAX = 0.271     # longest such step, m
    HURRY = 1          # how much less settled the body may be when a step is urgent
    ROLL = 0.325          # waist sideways bend limit, rad
    ANGLE_COST = 6.015    # cost per rad of bat angle the arm can't reach
    AWKWARD = 10.996        # cost per m of playing a forehand too close, or a backhand across the body
    TWIST = 0.572          # waist yaw limit, rad
    FOOT_FWD = -0.02       # feet ahead of the centre of mass of the ready pose, m
    STROKE_ACC = np.array([40, 25, 25, 80, 80, 90, 100, 150, 150, 150.0])   # rad/s^2 for the stroke
    COMMIT = 0.1        # stop re-planning this long before contact, s
    FOOTWORK, STEP_TIME = True, 0.48               # s per full step (both feet)
    ROAM = np.array([[-0.30, -0.50], [0.123, 0.50]])   # stance centre limits (x, y) from the middle, m
    REACH_X = 0.06       # forward/back error the arm takes up without a step, m
    # One step: swing time (s), foot lift (m), longest single step (m), weight-over margin (m).
    STEP_T, STEP_H, STEP_MAX, STEP_ON = 0.173, 0.042, 0.157, 0.084
    STRIKE_X = -1.324     # preferred contact point
    DETOUR_ACC = 50.0
    FREEZE, SERVE_VMAX, GAP_COST = True, 5.0, 60.0
    TRAVEL, LATE = 0.042, 0.216   # cost per rad of arm repositioning; furthest behind the usual strike point, m
    VMAX = 2.5           # fastest return swing the arm follows accurately, m/s
    STRIKE_Z = 1.003      # preferred height to strike a return
    SERVE_Z = 1.06       # preferred height to strike a serve
    MAX_LEAN = 0.091      # refuse strokes that carry the centre of mass past the toes, m
    PULL_X = 1.227         # with both feet down, bring the weight this far towards the leading foot
    LEAN_IN = 0.075       # lean this far towards a forward/back step before lifting the foot, m
    STEP_X = 0.14        # longest step forward or back: the weight must stay over the soles, m
    # Quick step in to a short ball: hardest push (m), lean before lifting per metre of step, and pull towards the landing spot.
    DASH_PUSH, DASH_LEAN, DASH_X, DASH_MAX = 0.2, 0.55, 2.5, 0.2
    DASH_LEAN_MAX = 0.12     # as MAX_LEAN, for strokes on a quick step in, m
    SAFE_LOW, SAFE_TOP = 0.15, 30.0     # the reply on a quick step in, at full stretch: least height over the net, m; most topspin, rad/s
    DASH_ROAM = 0.24     # furthest forward a quick step in may take the stance, m
    DASH_TIME, DASH_SIDE, DASH_SLACK = 0.45, 0.1, 0.1     # least time to contact, s; most sideways on the way, m; left to the arm, m
    DASH_CURVE = np.array([[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.2], [0, .02, .1, .26, .46, .67, .82, .93, 1.05, 1.13, 1.25]])  # time, s -> share done (measured)
    ROAM_Y = 0.62         # furthest to the side a step for a ball may take the stance, m
    STEP_AGAIN = 0.35     # wait after a landing before the body is settled enough for another step, s
    DOUBLE_T, SIDE_FIRST = 0.75, 0.25     # least time to contact for two lunges in a row, s; wider than this, go straight to the side even if the ball is short, m
    MOVING_COST = 4.0     # cost per m/s of body speed at contact
    NET_COST, NET_ROOM = 40.0, 0.06     # cost per m by which the ball would pass lower than this over the net, with the bat as the arm can really hold and swing it, m
    SLOW = 0.5           # extra bat speed asked for while moving or reaching far forward, where the bat comes through slow
    WRIST_USE, WRIST_ACC = 0.25, 75.0     # share of the stroke given to the wrist's yaw joint, whose motor is small; its acceleration, rad/s^2
    PLANT_URGENT = 0.2     # as PLANT, for a step to the ball now coming, s
    SIDE_CURVE = np.array([[0, .1, .2, .3, .4, .5, .6, .7, .85, 1.0], [0, .07, .3, .58, .78, .9, .98, 1.0, 1.05, 1.08],
                           [0, .04, .22, .47, .64, .74, .84, .95, 1.09, 1.15],
                           [0, .05, .23, .3, .4, .47, .54, .64, .83, .92]])     # the same to the side: short step (16 cm), lunge (27 cm), two lunges (54 cm)
    CALM_WAIT = 0.1        # expected wait before a step if the body is not settled yet, s
    LEAD_X, AIR_X = 1.5, 0.0   # stepping: lean the weight over the leading foot; correct for a lagging pelvis
    FIDGET, PLANT = 0.07, 0.4   # leftover distance not worth a step, m; no new step this close to contact, s
    SET_TIME, SETTLE = 0.1, True  # feet down this long before contact, s; cut a walk short for a ball
    FRONT = 0.02         # don't wait for the ball closer to the table than this, m
    FOLLOW, PATIENCE = 0.07, 0.6   # forward/back: weight this near the leading foot before closing up, m; or after s
    REST = 0.359          # no new step this soon after a stroke, s
    CALM = 0.1          # lift a foot by choice only below this body speed, m/s (tilt and offset scale with it)
    SYNC, OPEN = 0.06, 0.05    # correct the planned stance if the feet landed this far off; uneven stance left alone, m
    STAGGER = 0.0        # left foot ahead by twice this, m (staggering made falls more common)

    def __init__(self, m, d, name, rng, noise=True):
        self.m, self.d, self.name, self.rng, self.noise = m, d, name, rng, noise
        self.s = 1 if name == "a" else -1
        self.km = robot_only()
        self.kd = mujoco.MjData(self.km)
        km = self.km
        j0 = m.joint(f"{name}_floating_base_joint")
        self.q0, self.v0 = j0.qposadr[0], j0.dofadr[0]
        self.act = np.array([m.actuator(f"{name}_{km.actuator(i).name}").id for i in range(km.nu)])
        for key, (kp, kd) in self.GAINS.items():
            for i in self.act:
                if key in m.actuator(i).name:
                    m.actuator_gainprm[i, 0], m.actuator_biasprm[i, 1:3] = kp, (-kp, -kd)
        self.kp = m.actuator_gainprm[self.act, 0]
        self.kv = -m.actuator_biasprm[self.act, 2]
        jn = lambda n: km.joint(n + "_joint").qposadr[0] - 7
        self.arm = np.array([jn(n) for n in ARM])
        self.legs = [np.array([jn(f"{side}_{n}") for n in LEG]) for side in ("left", "right")]
        rng_all = km.jnt_range[1:]
        self.lo, self.hi = rng_all[:, 0] + 0.03, rng_all[:, 1] - 0.03
        w = self.arm[:3]                    # the trunk is heavy: only modest twist and lean
        self.lo[w] = [-self.TWIST, -self.ROLL, -0.10]
        self.hi[w] = [self.TWIST, self.ROLL, self.BOW]
        self.site = km.site("blade").id
        self.feet = [km.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.ab = np.array([km.body(b).id for b, *_ in ARM_BALLS])
        self.ao, self.ar = np.array([o for _, o, _ in ARM_BALLS]), np.array([r for *_, r in ARM_BALLS])
        self.tb = np.array([km.body(b).id for b, *_ in TRUNK])
        self.t1, self.t2 = np.array([a for _, a, _, _ in TRUNK]), np.array([b for _, _, b, _ in TRUNK])
        self.tr = np.array([r for *_, r in TRUNK])
        self.root = m.body(f"{name}_pelvis").id
        self.wfeet = [m.body(f"{name}_{x}_ankle_roll_link").id for x in ("left", "right")]
        self.Jc, self.Jp, self.Jr = (np.zeros((3, m.nv)) for _ in range(3))
        self.jp, self.jr = np.zeros((3, km.nv)), np.zeros((3, km.nv))
        self.foot, self.foot_z = np.array([[0, self.STANCE], [0, -self.STANCE]]), np.zeros(2)
        self.base = 0.0                 # forward/back body position used for clearance checks
        self.step = None
        self.stand = self._stance()
        self.reset()

    # -- frames ---------------------------------------------------------------
    def canon(self, v):
        return (self.s * v[0], self.s * v[1], v[2])

    def pelvis(self):
        """Measured pelvis position (own frame) and quaternion."""
        q = self.d.qpos[self.q0:self.q0 + 7]
        w, x, y, z = q[3:]
        quat = q[3:].copy() if self.s == 1 else np.array([-z, -y, x, w])   # qz(pi) * q
        return np.array(self.canon(q[:3])), quat

    def pelvis_vel(self):
        v = self.d.qvel[self.v0:self.v0 + 6]
        w = np.zeros(3)
        mujoco.mju_rotVecQuat(w, v[3:], self.d.qpos[self.q0 + 3:self.q0 + 7])
        return np.array(self.canon(v[:3])), np.array(self.canon(w))

    # -- posture --------------------------------------------------------------
    def _leg_ik(self, q, pelvis, iters, quat=(1, 0, 0, 0), legs=(0, 1)):
        """Joint angles that keep the soles flat at the stance with the pelvis at `pelvis` (upright unless `quat` is given)."""
        km, kd = self.km, self.kd
        for _ in range(iters):
            kd.qpos[:3], kd.qpos[3:7], kd.qpos[7:] = pelvis, quat, q
            mujoco.mj_kinematics(km, kd)
            mujoco.mj_comPos(km, kd)
            for i in legs:
                leg, body, sy = self.legs[i], self.feet[i], 1 - 2 * i
                want = np.array([self.foot_x + self.foot[i, 0] + sy * self.STAGGER, self.foot[i, 1], 0.038 + self.foot_z[i]])
                if self.step and i == self.step["foot"]:
                    want[:2] += self.air_fix        # aim the foot in the air from where the pelvis really is
                mujoco.mj_jacBody(km, kd, self.jp, self.jr, body)
                rot = kd.xmat[body].reshape(3, 3)
                er = 0.5 * np.array([rot[1, 2] - rot[2, 1], rot[2, 0] - rot[0, 2], rot[0, 1] - rot[1, 0]])
                e = np.concatenate([want - kd.xpos[body], er])
                J = np.vstack([self.jp, self.jr])[:, 6 + leg]
                q[leg] += J.T @ solve_sym(J @ J.T + 1e-5 * EYE6, e)
            q[:] = np.clip(q, self.lo, self.hi)
        return q

    def _stance(self):
        q = np.zeros(self.km.nq - 7)
        for leg in self.legs:
            q[leg] = [-0.4, 0, 0, 0.8, -0.4, 0]
        q[self.arm] = READY
        for n, v in (("left_shoulder_pitch", 0.25), ("left_shoulder_roll", 0.6), ("left_elbow", self.LEFT_ELBOW)):
            q[self.km.joint(n + "_joint").qposadr[0] - 7] = v
        self.foot_x = -STAND_X - 0.03
        for _ in range(3):                  # feet under the centre of mass (ankle is 3.5 cm behind mid-sole)
            self._leg_ik(q, (-STAND_X, 0, self.CROUCH), 40)
            self.foot_x = float(self.kd.subtree_com[1][0]) - 0.035 + self.FOOT_FWD
        return self._leg_ik(q, (-STAND_X, 0, self.CROUCH), 40)

    def reset(self):
        d = self.d
        d.qpos[self.q0:self.q0 + 3] = (-self.s * STAND_X, self.s * self.HOME_Y, self.CROUCH)
        d.qpos[self.q0 + 3:self.q0 + 7] = (1, 0, 0, 0) if self.s == 1 else (0, 0, 0, 1)
        d.qpos[self.q0 + 7:self.q0 + 36] = self.stand
        d.qvel[self.v0:self.v0 + 35] = 0
        self.q_ref = self.stand.copy()
        self.sway = self.sway_v = self.sway_to = 0.0
        start = np.array([0.0, self.HOME_Y])
        self.foot, self.foot_z = np.array([[0, self.STANCE], [0, -self.STANCE]]) + start, np.zeros(2)
        self.home = start.copy()         # where the stance should be centred (x, y), from the start position
        self.next_home = None           # where to stand after the stroke, if the shot says so
        self.base, self.off_x, self.lead = 0.0, 0.0, 0
        self.air_fix, self.synced, self.arrived = np.zeros(2), True, False
        self.push, self.push_t, self.drag = 0.0, None, False
        self.dash_t = None              # when the present quick step in began
        self.side_t = None              # when the present step to the side for a ball began
        self.stretched = False          # the stroke under way was planned with a quick step in
        self.went, self.size = -1.0, 0.0        # when the last step of any kind began, and how far it takes the body sideways
        self.step, self.t_land, self.t_swung = None, -1.0, -1.0
        self.com = self.com_v = np.zeros(3)
        self.com_z = None
        self.leg_ff = np.zeros(29)
        self.segs = [(0.0, 1.0, quintic(READY, 0 * READY, 0 * READY, READY, 0 * READY, 1.0))]
        self.gap, self.why = 1.0, None
        self.long = self.STEP_MAX
        self.urgent = self.reached = -1.0       # until when a step is urgent; when the bat last stretched for a lost ball
        self.faced = self.faced_now = 0.0
        self.strike = self.t_hit = None
        self.hold, self.first_plan = 0.0, True

    # -- arm ------------------------------------------------------------------
    _poses = {}

    def _pose_library(self, face):
        """Many arm poses that hold the bat facing the net in the hitting zone: (blade - pelvis, normal, joints)."""
        if face not in self._poses:
            km, kd, rng = self.km, self.kd, np.random.default_rng(7)
            lo, hi, rest = self.lo[self.arm], self.hi[self.arm], FORE if face > 0 else BACK
            full, keep = self.stand.copy(), []
            kd.qpos[:3], kd.qpos[3:7] = (0, 0, self.CROUCH), (1, 0, 0, 0)
            for _ in range(60000):
                q = rest + rng.normal(size=len(rest)) * rng.choice((0.25, 0.5, 0.9)) * (hi - lo) * 0.3
                q = np.clip(q, lo, hi)
                full[self.arm] = q
                kd.qpos[7:] = full
                mujoco.mj_kinematics(km, kd)
                b, n = kd.site_xpos[self.site], kd.site_xmat[self.site].reshape(3, 3)[:, 1] * face
                if n[0] > 0.75 and b[0] > 0.12 and 0.75 < b[2] < 1.35 and self._clearance()[0] > 0.0:
                    keep.append(np.r_[b - (0, 0, self.CROUCH), n, q])
            self._poses[face] = np.array(keep)
        return self._poses[face]

    def _reach_ik(self, blade, normal, face, pelvis, quat):
        """Arm IK from the usual pose, then from the nearest known poses if that gets stuck."""
        def attempt(seed):
            q, ep, ea = self._arm_ik(seed, blade, normal, face, pelvis, quat, 30)
            return 40 * ep + 4 * ea + 10 * max(0.0, -self._gap), q, ep, ea, self._J, self._gap, self._lean, self._n
        best = attempt(FORE if face > 0 else BACK)
        if self.SEEDS and (best[2] > 0.02 or best[3] > 0.15):
            lib = self._pose_library(face)
            d = ((lib[:, :3] - (np.asarray(blade) - pelvis)) ** 2).sum(1) / 0.01 + ((lib[:, 3:6] - normal) ** 2).sum(1) / 0.04
            d = d + 0.3 * ((lib[:, 6:] - best[1]) ** 2).sum(1)
            for i in np.argsort(d)[:self.SEEDS]:
                new = attempt(lib[i, 6:])
                if new[0] < best[0]:
                    best = new
                if best[2] < 0.02 and best[3] < 0.15:
                    break
        *_, self._J, self._gap, self._lean, self._n = best
        return best[1:4]

    def _arm_ik(self, q, blade, normal, face, pelvis, quat, iters=25):
        """Blade centre and normal -> 10 joint angles. Returns (q, position error, angle error)."""
        km, kd, idx = self.km, self.kd, 6 + self.arm
        rest = FORE if face > 0 else BACK
        full = self.q_ref.copy()
        lo, hi = self.lo[self.arm], self.hi[self.arm]
        lo[9], hi[9] = lo[9] + self.WRIST_ROOM, hi[9] - self.WRIST_ROOM      # leave the wrist room to swing
        q = np.clip(q, lo, hi)
        n = np.asarray(normal)
        damp, best, last = 1e-4, None, False
        for i in range(iters + 1):
            last = last or i == iters
            if last:
                q = best[1]                 # finish on the best pose found, and measure that one
            full[self.arm] = q
            kd.qpos[:3], kd.qpos[3:7], kd.qpos[7:] = pelvis, quat, full
            mujoco.mj_kinematics(km, kd)
            mujoco.mj_comPos(km, kd)
            mujoco.mj_jacSite(km, kd, self.jp, self.jr, self.site)
            cur = kd.site_xmat[self.site].reshape(3, 3)[:, 1] * face
            ep, en = np.asarray(blade) - kd.site_xpos[self.site], cross(cur, n)
            if cur @ n < 0:
                en = en / (np.linalg.norm(en) + 1e-6)
            ang = math.acos(np.clip(cur @ n, -1, 1))
            if last or (np.linalg.norm(ep) < 2e-3 and ang < 0.01 and i > 4):
                break
            err = np.linalg.norm(ep) + 0.3 * ang
            if best is None or err < best[0]:
                best, damp = (err, q), max(1e-4, damp / 4)
            elif err > 1.3 * best[0] + 0.02:        # near full stretch the plain step overshoots: go back, step less
                q, damp = best[1], damp * 10
                if damp > 10:
                    last = True
                    continue
                e, J, Ji, null = keep
                Ji = (J * IK_W).T @ np.linalg.inv((J * IK_W) @ J.T + damp * np.eye(6))
                q = np.clip(q + np.clip(Ji @ e + (np.eye(len(q)) - Ji @ J) @ null, -0.35, 0.35), lo, hi)
                continue
            J = np.vstack([self.jp[:, idx], 0.3 * self.jr[:, idx]])
            e = np.concatenate([ep, 0.3 * en])
            Ji = (J * IK_W).T @ np.linalg.inv((J * IK_W) @ J.T + damp * np.eye(6))
            null = IK_REST * (rest - q) + 0.5 * np.clip(self._clearance()[1], -0.5, 0.5)
            if best[1] is q:
                keep = e, J, Ji, null
            q = np.clip(q + np.clip(Ji @ e + (np.eye(len(q)) - Ji @ J) @ null, -0.35, 0.35), lo, hi)
        self._n = cur.copy()
        self._J = np.vstack([self.jp[:, idx], self.jr[:, idx]])
        self._gap = self._clearance()[0]
        self._lean = kd.subtree_com[1][0] - self.foot_x - self.base - 0.035   # centre of mass ahead of mid-sole
        return q, float(np.linalg.norm(ep)), ang

    def _clearance(self, q=None):
        """Smallest arm-body gap and the joint direction that opens it (all gaps under MARGIN)."""
        km, kd = self.km, self.kd
        if q is not None:
            full = self.q_ref.copy()
            full[self.arm] = q
            kd.qpos[:3], kd.qpos[3:7], kd.qpos[7:] = (self.base - STAND_X, 0, self.CROUCH), (1, 0, 0, 0), full
            mujoco.mj_kinematics(km, kd)
            mujoco.mj_comPos(km, kd)
        c, off, dist = gaps(kd.xpos, kd.xmat, self.ab, self.ao, self.tb, self.t1, self.t2)
        gap = dist - self.ar[:, None] - self.tr
        push = np.zeros(len(self.arm))
        for i, j in zip(*np.nonzero(gap < MARGIN)):
            n = off[i, j] / (dist[i, j] + 1e-6)
            mujoco.mj_jac(km, kd, self.jp, None, c[i], self.ab[i])
            J = n @ self.jp[:, 6 + self.arm]
            mujoco.mj_jac(km, kd, self.jp, None, c[i], self.tb[j])
            J = J - n @ self.jp[:, 6 + self.arm]
            push += (MARGIN - gap[i, j]) * J / (J @ J + 0.02)
        # The table is in the way too: stay above it when over (or just in front of) its edge.
        low = c[:, 2] - self.ar - B.TABLE_Z
        over = c[:, 0] + self.ar > -B.HL - 0.02
        for i in np.nonzero(over & (low < MARGIN))[0]:
            mujoco.mj_jac(km, kd, self.jp, None, c[i], self.ab[i])
            J = self.jp[2, 6 + self.arm]
            push += min(MARGIN - low[i], 0.15) * J / (J @ J + 0.02)
        worst = min(gap.min(), low[over].min() if over.any() else 1.0)
        push[:3] = 0.0                      # dodge with the arm, not the trunk
        return float(worst), push

    def _detour(self, coef, T, iters=8):
        """Bend a swing around the body. Returns (coefficients, smallest gap left)."""
        shape = bump(T)[:, None]
        most = min(1.5, self.DETOUR_ACC * T * T / 25)      # a detour must stay within the motors' means
        base, delta = coef, np.zeros(coef.shape[1])
        best, best_gap = coef, -1.0
        for _ in range(iters):
            step, worst = np.zeros_like(delta), 1.0
            for s in (0.15, 0.3, 0.42, 0.54, 0.66, 0.78, 0.88):
                gap, push = self._clearance(evaluate(coef, s * T)[0])
                worst = min(worst, gap)
                h = 64 * s**3 * (1 - s) ** 3
                step += push * h / (h * h + 0.1)
            if worst > best_gap:
                best, best_gap = coef, worst
            if worst > 0.6 * MARGIN:
                break
            delta = np.clip(delta + np.clip(0.6 * step, -0.4, 0.4), -most, most)
            coef = base + shape * delta
        return best, best_gap

    def _arm_vel(self, v):
        """Joint speeds giving the blade velocity v with little rotation."""
        # Joints are used in proportion to how fast they can go (the waist is slow and heavy).
        W = (QD_MAX / 25) ** 2
        W[:3] *= self.TRUNK_SWING
        W[9] *= self.WRIST_USE
        J = np.vstack([self._J[:3], 0.05 * self._J[3:]])
        e = np.concatenate([v, np.zeros(3)])
        qd = W * (J.T @ solve_sym((J * W) @ J.T + 1e-4 * EYE6, e))
        k = np.max(np.abs(qd) / QD_MAX)
        qd = qd / max(1.0, k)
        self._short = float(np.linalg.norm(self._J[:3] @ qd - v))      # bat speed the arm can't deliver
        self._spin = float(np.linalg.norm(self._J[3:] @ qd))           # how fast the bat turns at contact
        return qd

    def ref(self, t):
        """Joint reference (q, qd, qdd); holds the last pose after the final segment."""
        for t0, T, c in self.segs:
            if t <= t0 + T:
                return evaluate(c, max(0.0, t - t0))
        q = evaluate(c, T)[0]
        return q, 0 * q, 0 * q

    def _move(self, t, q, v, T):
        coef = quintic(*self.ref(t), q, v, T)
        if T > 0.25:
            coef, self.gap = self._detour(coef, T)
        self.segs = [(t, T, coef)]

    def _windup(self, q, v):
        """Short stroke into (q, v): (duration, start pose), with the start kept off the body."""
        T = float(np.clip(1.9 * self.STRETCH * np.max(np.abs(v) / np.append(self.STROKE_ACC[:9], self.WRIST_ACC)), 0.12, 0.30))
        pre = q - 0.42 * T * v
        for _ in range(12):
            pre = np.clip(pre, self.lo[self.arm], self.hi[self.arm])
            gap, push = self._clearance(pre)
            if gap > 0.6 * MARGIN:
                break
            pre = pre + np.clip(0.5 * push, -0.15, 0.15)
        return T, pre

    def _stroke_gap(self, q, v):
        """Smallest arm-body gap along the stroke into (q, v)."""
        T, pre = self._windup(q, v)
        z = np.zeros_like(q)
        c = quintic(pre, z, z, q, v, T)
        return min(self._clearance(evaluate(c, f * T)[0])[0] for f in (0.0, 0.35, 0.65, 0.85))

    def _swing(self, t, q, v, u):
        """Go to the wind-up pose, then stroke through (q, v), u seconds from now."""
        T, pre = self._windup(q, v)
        z = np.zeros_like(q)
        if u < T + 0.12:
            return self._move(t, q, v, u)
        self._move(t, pre, z, u - T)
        self.segs.append((t + u - T, T, quintic(pre, z, z, q, v, T)))

    def _correct(self, t, q, v):
        """Nudge the current stroke so it ends at (q, v) at the same time, keeping its path."""
        t0, T0, coef = self.segs[-1]
        tau = max(0.0, t - t0)
        T = T0 - tau
        c = np.array([sum(math.comb(j, i) * tau ** (j - i) * coef[j] for j in range(i, 7)) for i in range(7)])
        end, end_v, _ = evaluate(c, T)
        z = np.zeros_like(q)
        new = (t0 + tau, T, c + quintic(z, z, z, q - end, v - end_v, T))
        self.segs = [new] if tau > 0 else self.segs[:-1] + [new]

    def recover(self, t):
        self.t_swung = t
        self.strike = self.t_hit = None
        self.first_plan, self.sway_to, self.dash_t, self.side_t = True, 0.0, None, None
        if self.FOOTWORK:
            if self.next_home is not None:
                self.home = np.clip(np.multiply(self.next_home, self.WANDER) + (self.DEEP if self.faced > self.POWER else 0.0, self.HOME_Y), *self.ROAM)
            else:                                   # drift back to the middle
                start = np.array([0.0, self.HOME_Y])
                off = self.mid - start
                self.home = start + 0.3 * off if np.abs(off).max() > 0.12 else self.mid
        if self.home[0] > self.FRONT:
            self.home = np.array([0.0, self.home[1]])
        self.arrived = False
        self.base = float(self.home[0])
        self._move(t, READY, 0 * READY, 0.55)

    # -- planning -------------------------------------------------------------
    def observe(self, p, v, w):
        """Ball state in the own frame, with camera-like noise."""
        p, v, w = self.canon(p), self.canon(v), self.canon(w)
        if self.noise:
            r = self.rng.normal
            p = tuple(x + r(0, 0.002) for x in p)
            v = tuple(x + r(0, 0.02) for x in v)
            w = tuple(x + r(0, 4.0) for x in w)
        return p, v, w

    def plan(self, t, ball, shot: Shot, serve=False, delay=0.0, bounced=False):
        """(Re)plan the swing at an incoming ball (world state), which starts moving after `delay`.
        True if a strike was found."""
        p, v, w = self.observe(*ball)
        path, hits = B.predict(p, v, w)
        path = [(u + delay, *rest) for u, *rest in path]
        all_path = path
        pelvis, quat = self.pelvis()
        lin, ang = self.pelvis_vel()
        if not serve and not bounced:
            self.faced_now = max(self.faced_now, B.norm(v)) if self.strike else B.norm(v)
        t_own = -1.0 if serve or bounced else next((h[0] for h in hits if h[1][0] < 0), None)
        if t_own is None:
            return False
        options = []
        if self.strike:                     # contact time is fixed: refine where the ball will be
            u = self.t_hit - t
            i = next((i for i, x in enumerate(path) if x[0] >= u), None)
            if not i or (not bounced and u <= t_own):
                self.why = 'no option'
                return False
            (u0, *s0), (u1, *s1) = path[i - 1], path[i]
            f = (u - u0) / (u1 - u0)
            options = [(0.0, u, *(B.add(B.mul(a, 1 - f), B.mul(b, f)) for a, b in zip(s0, s1)))]
            path = []
        for u, q, qv, qw in path:
            if u <= max(t_own + 0.03, 0.05) or not (self.SERVE_Z - 0.07 if serve else 0.82) < q[2] < self.Z_TOP:
                continue
            if serve and qv[2] > -0.3:          # strike a serve on the way down
                continue
            if not serve and len(hits) > (0 if bounced else 1) and u >= hits[0 if bounced else 1][0]:
                break
            for may_step in ((False, True) if self.FOOTWORK and not serve else (False,)):
                x = self._reach_step((q[0] - self.STRIKE_X, self.mid[1]), u)[0] if may_step else self.mid[0]
                off = q[0] - self.STRIKE_X - x
                if not -self.LATE < off < self.OVER:
                    continue
                cost = 3 * abs(off) + 2 * abs(q[2] - (self.SERVE_Z if serve else self.STRIKE_Z)) - 0.6 * min(u, 0.5)
                options.append((cost, u, q, qv, qw, may_step))
        if self.strike:
            options = [(*options[0], False)]
        if not options:
            self.why = 'no option'
            return self._chase(t, all_path, t_own, serve)
        options.sort(key=lambda o: o[0])
        best = None
        warm = self.strike.v_out if self.strike else None
        picks = options if self.strike else [o for m in (False, True) for o in self._spread([o for o in options if o[5] == m])]
        solved = {}
        for _, u, q, qv, qw, may_step in picks:
            if serve and self.strike and self.FREEZE:
                k, u = self.strike, self.t_hit - t       # known toss: keep the aim, only track the body
            else:
                safe = not serve and (self.stretched if self.strike else self.dash_t is not None or (may_step and self._is_dash(q, u)))
                if (u, safe) not in solved:
                    aim = self._safe(shot) if safe else shot
                    solved[u, safe] = solve(q, qv, qw, aim, serve=serve, warm=warm, v_max=self.SERVE_VMAX if serve else aim.swing or self.VMAX)
                k = solved[u, safe]
            for face in ((self.face,) if self.strike else (-1,) if serve else (1, -1)):     # backhand serves are the reliable ones
                dv, dn = CALIBRATION[bool(serve), face]
                normal = np.array(k.n) + (0, 0, dn)
                normal /= np.linalg.norm(normal)
                want_y = q[1] + (0.36 if face > 0 else -0.16)
                home = self.home
                if not self.strike and not serve:
                    home = self.mid if not self.stepping() else self._settled() if self.SETTLE else self.home
                    if may_step:
                        home = self._reach_step((q[0] - self.STRIKE_X, want_y), u)
                        if np.linalg.norm(home - self.mid) < 0.05:
                            continue                # no step wanted, or no time for one
                self.base = float(home[0])
                sway = self.sway_to if self.strike else float(np.clip(want_y - home[1], -self.SWAY, self.SWAY))
                body, speed = pelvis.copy(), 0.0
                if not serve and (self.side_t is not None or self.stepping() or (may_step and abs(home[1] - self.mid[1]) > 0.04)):
                    way = home[1] + sway - pelvis[1]
                    body[1] += self._sided(t, u, way, home[0] - self.mid[0]) * way
                    speed = abs(way) * (self._sided(t, u + 0.03, way, home[0] - self.mid[0]) - self._sided(t, u - 0.03, way, home[0] - self.mid[0])) / 0.06
                elif self.REAL_BODY:              # how far the weight shift and the step will really have got
                    k_sway = 1 - (1 + self.SWAY_W * u) * math.exp(-self.SWAY_W * u)
                    k_step = min(1.0, max(0.0, u - 0.08) / self.STEP_LAG)
                    body[1] += k_sway * (self.mid[1] + sway - pelvis[1]) + k_step * (home[1] - self.mid[1])
                else:
                    body[1] += min(1.0, u / 0.25) * (home[1] + sway - pelvis[1])
                if self.dash_t is not None or (may_step and home[0] > self.mid[0] + 0.04):
                    body[0] += self._dashed(t, u) * (home[0] - STAND_X + self.off_x - pelvis[0])
                elif may_step or self.stepping():
                    body[0] += min(1.0, u / 0.25) * (home[0] - STAND_X + self.off_x - pelvis[0])
                bq = quat
                if u < 0.12:                    # carry the body's present motion to contact (its turning is a wobble: leave that out)
                    body = pelvis + 0.95 * u * lin
                qh, ep, ea = (self._arm_ik(self.q_hit, k.blade, normal, face, body, bq, 12) if self.strike
                              else self._reach_ik(k.blade, normal, face, body, bq))
                drift = 0.7 * (lin + cross(ang, np.array(k.blade) - body)) if u < 0.12 else 0
                want = np.array(k.v)
                if not serve:                   # the bat will really face this way: still send the ball to the target
                    want = want + self.REDIRECT * (redirect(k, qv, qw, self._n - (0, 0, dn)) - want)
                slow = 0.0 if serve else self.SLOW * (min(speed, 0.8) + 2 * min(0.15, max(0.0, q[0] - body[0] - 0.5)))
                extra = np.array([slow, 0.0, 0.4 * slow])
                vh = self._arm_vel(want + dv - drift + extra)
                over = 1.0
                if not serve:
                    real = self._n - (0, 0, dn)
                    lag = np.array([0.1, 0.0, 0.0])         # measured: a little slower than asked for even on easy balls
                    over = self._over_net(q, qv, qw, self._J[:3] @ vh - dv + drift - extra - lag, real)
                lean, gap, short, turn = self._lean, self._gap, self._short, self._spin
                if not self.strike:
                    gap = min(gap, self._stroke_gap(qh, vh))
                rel = q[1] - home[1]            # measured: these strokes come out slow and crooked
                awkward = (0.0 if serve else max(0.0, rel + 0.25) if face > 0 else max(0.0, -0.05 - rel))
                most_lean = self.DASH_LEAN_MAX if self.dash_t is not None or (self.strike and self.stretched) or home[0] > self.mid[0] + 0.04 else self.MAX_LEAN
                cost = (40 * ep + self.ANGLE_COST * ea + self.AWKWARD * min(awkward, 0.3)
                        + (0.0 if serve else self.LATE_COST * (max(0.0, self.STRIKE_X + home[0] - 0.03 - q[0]) + 0.1 * max(0.0, -0.8 - qv[2])))
                        + 20 * max(0.0, lean - 0.03) + self.GAP_COST * max(0.0, 0.01 - gap)
                        + (self.STEP_COST + np.linalg.norm(home - self.mid) if may_step else 0.0) + 0.15 * B.norm(k.v)
                        + self.NET_COST * max(0.0, self.NET_ROOM - over) + self.MOVING_COST * speed + self.SHORT_COST * short + self.TURN_COST * turn
                        + self.TRAVEL * float(np.abs(qh - self.ref(t)[0]).max()))
                if ep > 0.05 or ea > 0.4 or lean > most_lean:
                    cost += 100.0                    # only if nothing feasible exists
                if best is None or cost < best[0]:
                    best = (cost, k, face, sway, qh, vh, u, ep, ea, lean, home, most_lean, over)
        if best is None:
            self.why = 'no option'
            return self._chase(t, all_path, t_own, serve)
        _, k, face, sway, qh, vh, u, ep, ea, lean, home, most_lean, over = best
        self.base = float(home[0])
        self.why = dict(short=self._short, turn=self._spin, ep=ep, ea=ea, lean=lean, gap=self._gap, u=u, y=k.p[1], x=k.p[0], z=k.p[2], step=home - self.mid, face=face, over=over)
        if ep > 0.05 or ea > 0.4 or lean > most_lean:
            return self._chase(t, all_path, t_own, serve)
        again = self.strike is not None
        if not again and not serve:
            self.faced = self.faced_now if bounced else B.norm(v)       # how hard the opponent is hitting
        self.strike, self.face, self.sway_to, self.q_hit, self.t_hit = k, face, sway, qh, t + u
        if np.abs(home - self.home).max() > 0.03:
            self.arrived = False
        self.ik_error, self.home = (ep, ea), np.array(home, float)
        self.next_home = shot.stand
        if not again and np.linalg.norm(home - self.mid) > 0.05:
            self._hurry(t)
            self.long = self.LUNGE_MAX if u < self.SET_TIME + self.STEP_TIME or abs(home[1] - self.mid[1]) > self.STEP_MAX else self.STEP_MAX
        if not again:
            self.stretched = self.dash_t is not None
        if again:
            self._correct(t, qh, vh)
        else:
            self._swing(t, qh, vh, u)
        return True

    def _chase(self, t, path, t_own, serve):
        """No stroke within reach: step towards the ball and stretch the bat out to it all the same. Always False."""
        if serve or self.strike or not self.CHASE:
            return False
        after = [(u, q) for u, q, *_ in path if u > t_own]
        if not after:
            return False
        near = min(after, key=lambda x: abs(x[1][0] - self.STRIKE_X))      # where the ball comes closest to the usual strike plane
        u, q = near
        far = q[1] - self.mid[1] - (0.16 if q[1] > self.mid[1] else -0.36)
        goal = self.mid.copy()
        short = q[0] - self.STRIKE_X - self.mid[0]
        if short > 0.1 and u > 0.3:                         # it drops short: move in, and across if need be
            goal[0] += min(short - self.DASH_SLACK, self.DASH_MAX)
            if abs(far) > self.SWAY:
                goal[1] += float(np.clip(far, -self.DASH_SIDE, self.DASH_SIDE))
                self.sway_to = math.copysign(self.SWAY, far)
        elif abs(far) > self.SWAY:
            goal[1] += float(np.clip(far, -self.LUNGE_MAX, self.LUNGE_MAX))
            self.sway_to = math.copysign(self.SWAY, far)
        if not self.stepping() and self.push_t is None:
            self.home, self.arrived = np.clip(goal, *self._limits()), False
            self._hurry(t)
            self.long = self.LUNGE_MAX
        if t > self.reached + 0.12 and u > 0.08:            # stretch out for it, without falling onto the table
            self.reached = t
            body, quat = self.pelvis()
            face = 1 if q[1] < body[1] - 0.1 else -1
            aim = np.array([min(q[0], self.STRIKE_X + 0.25), body[1] + np.clip(q[1] - body[1], -0.75, 0.6), np.clip(q[2], 0.88, 1.2)])
            pose, *_ = self._arm_ik(FORE if face > 0 else BACK, aim, (1.0, 0.0, 0.0), face, body, quat, 15)
            if self._lean < self.MAX_LEAN:
                self._move(t, pose, 0 * pose, max(0.2, min(u, 0.45)))
        return False

    @staticmethod
    def _spread(options, n=4, gap=0.05):
        """The best few strike times, at least `gap` seconds apart."""
        keep = []
        for o in options:
            if all(abs(o[1] - k[1]) >= gap for k in keep):
                keep.append(o)
        return keep[:n]

    def replan(self, t, ball, shot, serve=False, bounced=False):
        if self.t_hit is None or self.t_hit - t > self.COMMIT:
            self.plan(t, ball, shot, serve, bounced=bounced)

    # -- footwork ---------------------------------------------------------------
    def _reach_step(self, want, u):
        """Stance centre for a ball that wants the body at `want` (x, y) in u seconds."""
        need = np.asarray(want) - self.mid
        slack = np.array([self.REACH_X, self.SWAY])
        need = np.where(np.abs(need) > slack, need - np.sign(need) * 0.5 * slack, 0.0)
        steps = int((u - self.SET_TIME - (0.25 if self.stepping() else 0.0)) / self.STEP_TIME)
        far = np.linalg.norm(need)
        if far < 0.05:
            return self.mid
        most = self.LUNGE_MAX * (2 if u > self.DOUBLE_T else 1)
        if abs(need[1]) > self.SIDE_FIRST and u > self.LUNGE and not self.stepping():     # wide: lunge straight to the side, twice if there is time
            return np.clip(self.mid + (0.0, float(np.clip(need[1], -most, most))), *self._limits())
        if self._is_dash((want[0] + self.STRIKE_X,), u):      # short ball: quick step in
            d = np.array([min(want[0] - self.mid[0] - self.DASH_SLACK, self.DASH_MAX), np.clip(need[1], -self.DASH_SIDE, self.DASH_SIDE)])
            return np.clip(self.mid + d, *self._limits())
        if steps < 1:                           # no time for both feet: lunge with one
            if u < self.LUNGE or self.stepping():
                return self.mid
            if abs(need[1]) < 0.05:
                return self.mid
            need[0] = 0.0                       # straight to the side: leaning in first would cost time
            return np.clip(self.mid + need * min(1.0, self.LUNGE_MAX / abs(need[1])), *self._limits())
        most = steps * self.STEP_MAX
        if abs(need[1]) > most and not self.stepping():       # too wide for an ordinary step: lunge, straight to the side
            need[0], most = 0.0, max(most, self.LUNGE_MAX)
            far = abs(need[1])
        return np.clip(self.mid + need * min(1.0, most / far), *self._limits())

    def _is_dash(self, q, u):
        """Does a ball met at q in u seconds call for a quick step in, and leave time for one?"""
        return q[0] - self.STRIKE_X - self.mid[0] > 0.1 and u > self.DASH_TIME and not self.stepping()

    def _safe(self, shot):
        """The shot asked for, made easier to land at full stretch."""
        return replace(shot, top=min(shot.top, self.SAFE_TOP), low=None if shot.low is None else max(shot.low, self.SAFE_LOW))

    def _over_net(self, q, qv, qw, bat, face_n):
        """Height over the net of the ball that a bat facing face_n and moving at `bat` really sends back, m (-0.3 if it never gets there)."""
        n = tuple(map(float, face_n / np.linalg.norm(face_n)))
        v, w, _ = BOUNCE(qv, qw, n, tuple(map(float, bat)), B.RUBBER)
        p = q
        for _ in range(100):
            p2, v = B.fly(p, v, w, 0.01)
            if p[0] < 0 <= p2[0]:
                return max(-0.3, p2[2] - B.NET_TOP - B.R)
            if p2[2] < B.TABLE_Z:
                break
            p = p2
        return -0.3 if p[0] < 0 else 0.3

    def _limits(self):
        """Stance limits for a quick step in: nearer the table than the robot would ever wait."""
        return np.array([self.ROAM[0][0], -self.ROAM_Y]), np.array([self.DASH_ROAM, self.ROAM_Y])

    def _hurry(self, t):
        """The step to `home` is for the ball now coming."""
        self.dash_t = t if self.home[0] > self.mid[0] + 0.04 else None
        self.side_t = t if abs(self.home[1] - self.mid[1]) > 0.04 else None
        far = abs(self.home[1] - self.mid[1])
        self.size = far + self.SWAY
        self.urgent = t + (0.75 if far > self.LUNGE_MAX + 0.05 else 0.3 if self.dash_t is None else 0.5)     # two lunges; or a step in, which needs time to get the weight moving

    def _dashed(self, t, u):
        """Share of the way still to go that a quick step in covers in the next u seconds."""
        share = lambda x: float(np.interp(x, *self.DASH_CURVE))
        now = share(t - self.dash_t) if self.dash_t is not None else 0.0
        if self.dash_t is None or (not self.stepping() and self.went < self.dash_t):
            u -= max(0.0, self.STEP_AGAIN - (t - self.t_land))
        return 0.0 if now > 0.98 else min(1.25, (share(u + (t - self.dash_t if self.dash_t is not None else 0.0)) - now) / max(0.3, 1 - now))

    def _sided(self, t, u, way, fwd=0.0):
        """As _dashed, for a step to the side; it may still have to wait for the body to settle after the last stroke."""
        x, *curves = self.SIDE_CURVE
        began = self.side_t if self.side_t is not None else self.went if self.stepping() else None
        if began is None or (began >= t and not self.stepping()):
            u -= max(0.0, self.REST_URGENT - (t - self.t_swung), 0.0 if self._calm(t) else self.CALM_WAIT, 0.0 if self._calm(t) and self.com_v[1] * way > 0.15 * abs(way) else self.STEP_AGAIN - (t - self.t_land))
            if fwd > 0.04:                      # a diagonal step leans forward first
                u -= max(0.0, 0.055 + 0.875 * fwd - (t - self.push_t if self.push_t is not None else 0.0))
            began = t
        size = abs(way) if began >= t else self.size
        a, b = np.clip((size - 0.2) / 0.11, 0, 1), np.clip((size - 0.35) / 0.2, 0, 1)
        curve = (1 - b) * ((1 - a) * curves[0] + a * curves[1]) + b * curves[2]
        share = lambda v: float(np.interp(v, x, curve))
        now = share(t - began)
        return 0.0 if now > 0.98 else min(1.15, (share(u + t - began) - now) / max(0.3, 1 - now))

    @property
    def mid(self):
        return self.foot.mean(axis=0)

    def _settled(self):
        """Where the stance ends up if the step under way is finished and no other is started."""
        i, side = self.lead, 1 if self.lead == 0 else -1
        out = self.step["p1"] if self.step and self.step["foot"] == i else self.foot[i]
        return np.clip(out - (0, side * self.STANCE), *self._limits())

    def _air(self):
        """The foot that is off the ground (0 left, 1 right), or -1."""
        return self.step["foot"] if self.step else -1

    def _calm(self, t):
        """Balanced enough to lift a foot by choice (steps begun off balance often end in a fall).
        Less strict after a wait, so that a small lasting offset can't block a step for good."""
        calm = self.CALM * (self.HURRY if t < self.urgent else 1.0) * (1 + min(0.5, max(0.0, t - max(self.t_land, self.t_swung) - 0.5)))
        _, q = self.pelvis()
        off = self.com[0] - self.foot_x - 0.035 - self.mid[0]
        v, lean = np.array(self.com_v[:2]), 0.4 * calm
        if t < self.urgent:            # already moving towards the ball: that helps, it isn't unsteadiness
            way = self.home - self.mid
            way = way / (np.linalg.norm(way) + 1e-9)
            v = v - np.clip(v @ way, 0.0, 0.6) * way
            lean *= 2
        return (self.com_z is not None and math.hypot(v[0], v[1]) < calm
                and 2 * math.hypot(q[1], q[2]) < lean and abs(off) < 0.4 * calm)

    def _open(self):
        """How far the feet are from their normal stance relative to each other."""
        (ax, ay), (bx, by) = self.foot.tolist()
        return math.hypot(ax - bx, ay - by - 2 * self.STANCE)

    def stepping(self):
        return self.step is not None or self._open() > self.OPEN

    def _footwork(self, t):
        """Step in any direction: one foot leads, the weight follows, the other foot closes up."""
        st = self.step
        if st:
            f = min(1.0, (t - st["t0"]) / self.STEP_T)
            g = f * f * (3 - 2 * f)
            i = st["foot"]
            self.foot[i] = st["p0"] + g * (st["p1"] - st["p0"])
            self.foot_z[i] = self.STEP_H * math.sin(math.pi * f) ** 2 if f < 1 else 0.0
            if f >= 1.0:
                self.step, self.t_land, self.synced = None, t, False
                if i != self.lead and np.linalg.norm(self.home - self.mid) < 0.05:
                    self.dash_t = self.side_t = None        # both feet are there: another step starts from rest
            return
        if t - self.t_land < 0.03:
            return
        if not self.synced and self._open() <= self.OPEN:
            # Step finished: move the planned stance to where the feet really are, keeping its shape.
            real = np.mean([self.canon(self.d.xpos[f])[:2] for f in self.wfeet], axis=0) - (self.foot_x, 0)
            if np.linalg.norm(real - self.mid) > self.SYNC:
                self.foot = self.foot + real - self.mid
            self.synced = True
        capture = self.com[1] + self.com_v[1] / 3.9
        need = self.home - self.mid
        far = np.linalg.norm(need)
        side = 1 if self.lead == 0 else -1
        if self._open() > self.OPEN:                          # close up once the weight is over
            self.push, self.push_t = 0.0, None
            behind = abs(self.com[0] + self.com_v[0] / 3.9 - 0.035
                         - self.canon(self.d.xpos[self.wfeet[self.lead]])[0])
            if side * (self.foot[self.lead, 1] - capture) < self.STEP_ON and (
                    behind < self.FOLLOW or t - self.t_land > self.PATIENCE):
                self.drag = False
                i = 1 - self.lead
                self.step = dict(foot=i, t0=t, p0=self.foot[i].copy(), p1=self.foot[self.lead] - (0, side * 2 * self.STANCE))
            else:
                self.drag = behind >= self.FOLLOW and t - self.t_land < self.PATIENCE
        elif far > (self.FIDGET if self.arrived else 0.05) and abs(self.sway_v) < 0.6 and not (
                self.t_hit is not None and self.t_hit - t < (0.2 if self.dash_t is not None else self.PLANT_URGENT if t < self.urgent else self.PLANT)) and t - self.t_swung > (self.REST_URGENT if t < self.urgent else self.REST) and (self.push_t is not None or self._calm(t)):
            if abs(need[0]) > 0.04 and self.LEAN_IN > 0:    # push off first: lean the way we are going, then lift
                go = math.copysign(1.0, need[0])
                self.push_t = t if self.push_t is None else self.push_t
                dash = go > 0 and t < self.urgent
                self.push = self.DASH_PUSH if dash else go * 0.12
                lean_in = max(self.LEAN_IN, self.DASH_LEAN * min(need[0], self.DASH_MAX)) if dash else self.LEAN_IN
                run = self.com[0] + self.com_v[0] / 3.9 - self.foot_x - 0.035 - self.mid[0]
                if go * run < lean_in and t - self.push_t < 0.5:
                    if self.side_t is not None and self.went < self.side_t:
                        self.side_t = t
                    return
            self.push, self.push_t, self.went = 0.0, None, t
            self.size = self.size if self.side_t is not None else abs(need[1]) + self.SWAY
            dash = need[0] > 0.04 and t < self.urgent
            most = max(self.long, self.DASH_MAX if dash else 0.0) if t < self.urgent else self.STEP_MAX
            self.arrived = far <= most                   # after this step, ignore small leftovers
            d = need * min(1.0, most / far, (self.DASH_MAX if dash else self.STEP_X) / max(1e-6, abs(need[0])))
            # Sideways, the near foot leads. Straight back or forward, the foot with less weight does.
            self.lead = (0 if d[1] > 0 else 1) if abs(d[1]) > 0.04 else (1 if capture > self.mid[1] else 0)
            p0 = self.foot[self.lead].copy()
            self.step = dict(foot=self.lead, t0=t, p0=p0, p1=p0 + d, dash=dash)
        else:
            self.push, self.push_t = 0.0, None
            if far > 0.05 and self.side_t is not None and self.went < self.side_t:      # still waiting to go: the clock hasn't started
                self.side_t = t

    # -- control (every physics step) -------------------------------------------
    def control(self, t, dt):
        if self.t_hit is not None and t > self.t_hit + 0.06:
            self.recover(t)                     # follow through, then back to ready
        q, v, a = self.ref(t)
        if self.t_hit is not None and t > self.t_hit:
            q, v = self.q_hit + (t - self.t_hit) * self._end_v(), self._end_v()
        # Critically damped shift of the body over the feet.
        self.sway_v += dt * (self.SWAY_W**2 * (self.sway_to - self.sway) - 2 * self.SWAY_W * self.sway_v)
        self.sway += dt * self.sway_v
        k = int(round(t / dt))
        self._footwork(t)
        moving = self.stepping()
        if moving and k % 2 == 0:
            px, py, _ = self.pelvis()[0]
            x = self.mid[0] - STAND_X
            self.air_fix[0] = self.AIR_X * np.clip(x + self.off_x - px, -0.15, 0.15)
            air = self._air()
            self._leg_ik(self.q_ref, (x, py, self.CROUCH), 1, legs=[i for i in (0, 1) if i != air])
            if air >= 0:                                # steer the foot in the air from where the body really is
                pos, quat = self.pelvis()
                self._leg_ik(self.q_ref, pos, 1, quat, [air])
        elif k % 5 == 0:
            self._leg_ik(self.q_ref, (self.mid[0] - STAND_X, self.mid[1] + self.sway, self.CROUCH), 1)
            self.off_x += 0.03 * (self.pelvis()[0][0] + STAND_X - self.mid[0] - self.off_x)
        d_q = self.d.qpos[self.q0 + 7:self.q0 + 36]
        d_v = self.d.qvel[self.v0 + 6:self.v0 + 35]
        ref = self.q_ref.copy()
        ref[self.arm] = np.clip(q, self.lo[self.arm], self.hi[self.arm])
        vel, acc = np.zeros_like(ref), np.zeros(self.m.nv)
        vel[self.arm] = v
        acc[self.v0 + 6 + self.arm] = a
        ff = np.zeros(self.m.nv)
        mujoco.mj_mulM(self.m, self.d, ff, acc)
        i0 = self.v0 + 6
        recoil = ff[self.v0:i0].copy()              # what the swing demands from the ground
        ff = (ff + self.d.qfrc_bias)[i0:i0 + 29]
        if k % 2 == 0:                              # balance runs at 250 Hz
            self.leg_ff[:] = 0.0
            self._balance(self.leg_ff, recoil)
        ff += self.leg_ff
        if self._air() >= 0:                        # the leg in the air follows its path stiffly
            leg = self.legs[self._air()]
            ff[leg] += 300 * (ref - d_q)[leg] - 6 * d_v[leg]
        self.d.ctrl[self.act] = ref + (self.kv * vel + ff) / self.kp

    def _balance(self, ff, recoil):
        """Ground forces that hold the centre of mass over the feet and the pelvis upright.

        A 6D wrench on the body is split over both soles (least squares), limited to what the
        soles can push, and turned into leg torques with the foot Jacobians.
        """
        m, d, s = self.m, self.d, self.s
        if self.com_z is None:
            self.mass = float(m.body_subtreemass[self.root])
            self.com_z = d.subtree_com[self.root][2]
        com = d.subtree_com[self.root]
        mujoco.mj_jacSubtreeCom(m, d, self.Jc, self.root)
        vel = self.Jc @ d.qvel
        R = [d.xmat[f].reshape(3, 3) for f in self.wfeet]
        sole = [d.xpos[f] + r @ np.array([0.035, 0.0, -0.035]) for f, r in zip(self.wfeet, R)]
        self.com, self.com_v = np.array(self.canon(com)), np.array(self.canon(vel))
        want = 0.5 * (sole[0] + sole[1])
        if self.stepping():
            closing = self.step and self.step["foot"] != self.lead
            aim = self.mid[1] if closing or (self.drag and not self.step) else self.foot[self.lead, 1] - 0.02 * (1 if self.lead == 0 else -1)
            want[1] = s * (aim + 0.9 * self.sway)
            if not closing:
                if self.step and self.step.get("dash"):     # drive towards where the foot will land, not where it is now
                    want[0] += s * self.DASH_X * (self.step["p1"][0] - self.mid[0])
                else:
                    want[0] += s * (self.LEAD_X if self.step else self.PULL_X) * (self.foot[self.lead, 0] - self.mid[0])
        else:
            want[1] += s * self.sway * 0.9
            want[0] += s * self.push
        want[2] = self.com_z
        vwant = np.array([0.0, s * self.sway_v * 0.9, 0.0])
        acc = np.array([35.0, 35.0, 60.0]) * (want - com) + np.array([11.0, 11.0, 14.0]) * (vwant - vel)
        force = self.mass * (np.clip(acc, -self.PUSH, self.PUSH) + np.array([0, 0, B.G]))
        q = d.qpos[self.q0 + 3:self.q0 + 7]
        up = np.array([0.0, 0.0, 1.0])
        P = np.zeros(9)
        mujoco.mju_quat2Mat(P, q)
        P = P.reshape(3, 3)
        tilt = cross(P[:, 2], up)
        tilt[2] = -s * P[1, 0]                       # keep facing the table
        omega = P @ d.qvel[self.v0 + 3:self.v0 + 6]
        moment = self.K_ROT * tilt - self.D_ROT * omega
        push = self.RECOIL * np.clip(recoil[:3], -80, 80)
        force += push
        moment += self.RECOIL * np.clip(P @ recoil[3:], -40, 40) + cross(d.xpos[self.root] - com, push)
        x = ground_forces(np.stack([c - com for c in sole]), force, moment, self.W_XY, self.W_ROT,
                          self._air())
        for i, (leg, f, c) in enumerate(zip(self.legs, self.wfeet, sole)):
            fx = x[6 * i:6 * i + 6]
            mujoco.mj_jac(m, d, self.Jp, self.Jr, c, f)
            cols = self.v0 + 6 + leg
            ff[leg] -= self.Jp[:, cols].T @ fx[:3] + self.Jr[:, cols].T @ fx[3:]

    def _end_v(self):
        return evaluate(self.segs[-1][2], self.segs[-1][1])[1]

    def blade(self):
        """World pose of the bat: centre, normal (+red side), velocity of the centre, spin."""
        d, m = self.d, self.m
        sid = m.site(f"{self.name}_blade").id
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel, 0)
        return d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3)[:, 1].copy(), vel[3:], vel[:3]

    def fallen(self):
        return self.d.qpos[self.q0 + 2] < 0.5
