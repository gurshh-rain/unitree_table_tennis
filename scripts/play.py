"""Watch a match.

Live window (macOS needs mjpython):  mjpython scripts/play.py --a policies/selfplay.npz --b policies/selfplay.npz
Video:                               python scripts/play.py --video media/match.mp4 --points 4
The ball's trail is coloured by spin: red topspin, blue backspin, white little spin.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco
import numpy as np

from ttennis.match import Match
from ttennis.policy import Chooser, load


def spin_colour(v, w):
    """Topspin component relative to the direction of travel."""
    h = np.hypot(v[0], v[1]) + 1e-6
    top = (-v[1] * w[0] + v[0] * w[1]) / h
    c = float(np.clip(top / 120, -1, 1))
    return top, ((1, 1 - c, 1 - c, 0.7) if c > 0 else (1 + c, 1 + 0.5 * c, 1, 0.7))


class Trail:
    def __init__(self, n=45):
        self.pts, self.n = [], n

    def add(self, m):
        if m.held:
            self.pts.clear()
        else:
            self.pts = (self.pts + [(np.array(m.p), spin_colour(m.v, m.w)[1])])[-self.n:]

    def draw(self, scene):
        for (p, _), (q, c) in zip(self.pts, self.pts[1:]):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), np.array(c, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006, p, q)
            scene.ngeom += 1


def camera(cam):
    cam.lookat[:] = (0, 0, 0.85)
    cam.distance, cam.azimuth, cam.elevation = 4.3, 62, -16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", type=int, default=0, help="stop after this many points (default: game to 11)")
    ap.add_argument("--video", help="write an mp4 instead of opening a window")
    ap.add_argument("--slow", type=float, default=1.0, help="2 = half speed")
    ap.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    a = ap.parse_args()
    match = Match(seed=a.seed, choose=Chooser([load(p) if p else None for p in (a.a, a.b)]))
    names = ["learned" if p else "baseline" for p in (a.a, a.b)]
    trail, k = Trail(), [0]

    def run():
        n = 0
        while True:
            total = sum(match.score)
            r = match.play_point((total // 2 if total < 20 else total) % 2)
            if r["winner"] >= 0:
                match.score[r["winner"]] += 1
            n += 1
            print(f"{match.score[0]}-{match.score[1]}  rally {len(r['shots'])}  {r['reason']}", flush=True)
            if (a.points and n >= a.points) or (max(match.score) >= 11 and abs(np.diff(match.score)[0]) >= 2):
                return

    if a.video:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
        font, small = ImageFont.load_default(30), ImageFont.load_default(20)
        w, h = a.size
        ren, cam = mujoco.Renderer(match.m, h, w), mujoco.MjvCamera()
        camera(cam)
        every = max(1, round(1 / 60 / match.dt / a.slow))
        fps = 1 / (every * match.dt * a.slow)
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        out = imageio.get_writer(a.video, fps=fps, codec="libx264", quality=8, macro_block_size=8)

        def step(m):
            k[0] += 1
            if k[0] % 4 == 0:
                trail.add(m)
            if k[0] % every:
                return
            ren.update_scene(m.d, cam)
            trail.draw(ren.scene)
            im = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(im, "RGBA")
            dr.rounded_rectangle((20, 20, 330, 112), 10, fill=(0, 0, 0, 150))
            for i, col in enumerate(((90, 150, 255), (255, 140, 60))):
                dr.text((36, 26 + 40 * i), names[i], font=font, fill=col)
                dr.text((280, 26 + 40 * i), str(m.score[i]), font=font, fill="white")
            if not m.held:
                top = spin_colour(m.v, m.w)[0] / (2 * np.pi)
                kind = "topspin" if top > 0 else "backspin"
                txt = f"{np.linalg.norm(m.v):4.1f} m/s   {abs(top):3.0f} rev/s {kind}   rally {len(m.shots)}"
                if m.reason:
                    txt = f"{m.reason}   rally {len(m.shots)}"
                dr.rounded_rectangle((20, h - 58, 470, h - 20), 10, fill=(0, 0, 0, 150))
                dr.text((36, h - 52), txt, font=small, fill="white")
            out.append_data(np.asarray(im))

        match.on_step = step
        run()
        out.close()
        print("wrote", a.video)
    else:
        from mujoco import viewer
        with viewer.launch_passive(match.m, match.d, show_left_ui=False, show_right_ui=False) as v:
            camera(v.cam)
            clock = [time.time()]

            def step(m):
                k[0] += 1
                if k[0] % 4 == 0:
                    trail.add(m)
                if k[0] % 8 == 0:
                    if not v.is_running():
                        raise SystemExit
                    v.user_scn.ngeom = 0
                    trail.draw(v.user_scn)
                    v.sync()
                    clock[0] += 8 * m.dt * a.slow
                    lag = clock[0] - time.time()
                    if lag > 0:
                        time.sleep(lag)
                    else:
                        clock[0] = time.time()

            match.on_step = step
            run()


if __name__ == "__main__":
    main()
