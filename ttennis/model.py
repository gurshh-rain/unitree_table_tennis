"""Builds the MuJoCo scene: table, net, ball marker and two Unitree G1s holding bats."""
from pathlib import Path

import mujoco
import numpy as np

from . import ball as B

G1 = Path(__file__).resolve().parent.parent / "assets/unitree_g1/g1.xml"
BLADE_R, BLADE_T = 0.080, 0.007        # half thickness
BLADE_POS = (0.245, 0.0, 0.0)          # in right_wrist_yaw_link; blade normal is link +y
STAND_X = 1.37 + 0.40                  # pelvis distance from the net
STANCE = 0.17                          # half distance between the feet
PELVIS_Z = 0.70

COLOURS = {"a": (0.10, 0.32, 0.85, 1), "b": (0.90, 0.33, 0.08, 1)}


def gains(joint):
    """(kp, kd) by joint name."""
    for key, g in (("ankle", (60, 2)), ("hip", (120, 5)), ("knee", (120, 5)), ("waist", (500, 12)),
                   ("wrist_pitch", (60, 1.5)), ("wrist_yaw", (60, 1.5)), ("", (200, 5))):
        if key in joint:
            return g


def g1_spec(player="a", collide=True):
    s = mujoco.MjSpec.from_file(str(G1))
    for k in list(s.keys):
        s.delete(k)
    for g in s.geoms:
        # Feet touch the floor. The heavy mesh-mesh collisions are not needed.
        if g.classname.name == "foot" and collide:
            g.contype, g.conaffinity, g.size = 2, 1, [0.008, 0, 0]
            g.friction = [1.0, 0.02, 0.001]
        else:
            g.contype = g.conaffinity = 0
            solid = ("torso_link", "head_link", "right_elbow_link", "left_elbow_link", "left_wrist_yaw_link")
            if collide and g.classname.name == "collision" and g.meshname in solid:
                g.contype = 4                       # body vs table
            # Arms vs own body: contype bit 8 meets conaffinity bit 8.
            arm = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link", "rubber_hand")
            trunk = ("torso_link", "head_link", "pelvis_contour_link", "hip_yaw_link", "hip_roll_link")
            shape = g.classname.name == "collision" or "rubber_hand" in g.meshname
            if collide and shape and g.meshname.endswith(arm):
                g.contype |= 8
                g.conaffinity |= 8 if g.meshname.startswith("left") else 0
            if collide and g.classname.name == "collision" and g.meshname.endswith(trunk):
                g.conaffinity |= 8
        if g.meshname in ("torso_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
                          "pelvis_contour_link", "left_knee_link", "right_knee_link"):
            g.rgba, g.material = COLOURS[player], ""
    for a in s.actuators:              # PD in the actuator (integrated implicitly), torque limits kept
        kp, kd = gains(a.name)
        lim = float(a.forcerange[1])
        a.set_to_position(kp=kp, kv=kd)
        a.inheritrange, a.ctrllimited = 0, False
        a.forcerange, a.forcelimited = [-lim, lim], True
    hand = s.body("right_wrist_yaw_link")
    y = [2**-0.5, 2**-0.5, 0, 0]       # cylinder axis z -> y
    for name, side, col in (("red", 1, (0.75, 0.05, 0.05, 1)), ("black", -1, (0.05, 0.05, 0.05, 1))):
        hand.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BLADE_R, BLADE_T / 2, 0],
                      pos=[BLADE_POS[0], side * BLADE_T / 2, 0], quat=y, rgba=col, mass=0.07,
                      contype=8 if collide else 0, conaffinity=0)
    hand.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.011, 0.014],
                  pos=[BLADE_POS[0] - BLADE_R - 0.04, 0, 0], rgba=(0.6, 0.4, 0.2, 1), mass=0.03,
                  contype=8 if collide else 0, conaffinity=0)
    # Bat vs table contact only.
    hand.add_geom(name="guard", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], pos=BLADE_POS,
                  mass=0, contype=4, conaffinity=0, rgba=(0, 0, 0, 0), group=4)
    hand.add_site(name="blade", pos=BLADE_POS)
    return s


def build():
    s = mujoco.MjSpec()
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080
    s.visual.headlight.ambient = [0.35] * 3
    s.visual.headlight.diffuse = [0.45] * 3
    s.visual.quality.shadowsize = 4096
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=256, height=256,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.32, .38, .46], rgb2=[.08, .09, .12])
    w = s.worldbody
    w.add_light(pos=[0, -1.5, 4], dir=[0, 0.3, -1], diffuse=[.6] * 3, castshadow=True,
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    box, plane = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE
    vis = dict(contype=0, conaffinity=0)
    w.add_geom(name="floor", type=plane, size=[6, 4, 0.1], rgba=[.45, .16, .14, 1], contype=1, conaffinity=2)
    th = 0.0125
    w.add_geom(name="table", type=box, size=[B.HL, B.HW, th], pos=[0, 0, B.TABLE_Z - th],
               rgba=[.05, .22, .42, 1], contype=0, conaffinity=4)
    white, z = [.95, .95, .95, 1], B.TABLE_Z + 0.0005
    for sy in (-1, 1):
        w.add_geom(type=box, size=[B.HL, .01, .0006], pos=[0, sy * (B.HW - .01), z], rgba=white, **vis)
    for sx in (-1, 1):
        w.add_geom(type=box, size=[.01, B.HW, .0006], pos=[sx * (B.HL - .01), 0, z], rgba=white, **vis)
        for sy in (-1, 1):
            w.add_geom(type=box, size=[.025, .025, .365], pos=[sx * 1.0, sy * .6, .367], rgba=[.1] * 3 + [1], **vis)
    w.add_geom(type=box, size=[B.HL, .0015, .0006], pos=[0, 0, z], rgba=white, **vis)
    half = B.HW + B.NET_OVER
    w.add_geom(type=box, size=[.002, half, B.NET_H / 2 - .006], pos=[0, 0, B.TABLE_Z + B.NET_H / 2 - .006],
               rgba=[.08, .08, .1, .55], **vis)
    w.add_geom(type=box, size=[.004, half, .007], pos=[0, 0, B.NET_TOP - .007], rgba=white, **vis)
    b = w.add_body(name="ball", mocap=True, pos=[0, 0, 1.5])
    b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[B.R, 0, 0], rgba=[1, .62, .1, 1], **vis)
    # A dark stripe makes the spin visible.
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B.R * 1.01, .003, 0], rgba=[.1, .1, .1, 1], **vis)
    for p, sx, q in (("a", -1, [1, 0, 0, 0]), ("b", 1, [0, 0, 0, 1])):
        frame = w.add_frame(pos=[0, 0, 0])
        s.attach(g1_spec(p), prefix=p + "_", frame=frame)
    m = s.compile()
    return m


def robot_only():
    """One canonical G1 (stands at -x, faces +x), used by each player for kinematics."""
    return g1_spec("a", collide=False).compile()
