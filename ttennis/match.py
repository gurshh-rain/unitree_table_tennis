"""Match engine: MuJoCo for the robots, ttennis.ball for the ball, plus the rules."""
import math

import mujoco
import numpy as np

from . import ball as B
from .model import BLADE_R, BLADE_T, build
from .player import Player
from .stroke import Shot

SUB = 4                       # ball steps per physics step
CLEAR = B.R + BLADE_T
LOW = (0.08, 0.13)            # the baseline's height over the net, m


def random_shot(rng, serving=False):
    """Baseline shot choice: a reliable topspin serve, then mixed topspin/backspin rally balls."""
    if serving:                       # this spin range lands about 90% of the time
        return Shot(rng.uniform(0.75, 1.0), rng.uniform(-0.4, 0.4), 0.5, rng.uniform(60, 120), rng.uniform(-30, 60))
    return Shot(rng.uniform(0.7, 1.1), rng.uniform(-0.35, 0.35), rng.uniform(0.44, 0.58),
                rng.uniform(-40, 150), rng.uniform(-50, 50), low=rng.uniform(*LOW) if LOW else None)


class Match:
    """`choose(match, who)` returns the Shot for player `who` (0/1) each time a ball comes to them."""

    def __init__(self, seed=0, choose=None, noise=True, on_step=None):
        self.m = build()
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.rng = np.random.default_rng(seed)
        self.players = [Player(self.m, self.d, n, self.rng, noise) for n in "ab"]
        self.choose = choose or (lambda match, who: random_shot(self.rng, self.serving))
        self.on_step = on_step
        self.wrists = [self.m.body(f"{n}_right_wrist_yaw_link").id for n in "ab"]
        self.palms = [self.m.body(f"{n}_left_wrist_yaw_link").id for n in "ab"]
        self.score, self.points = [0, 0], 0
        self.quat = np.array([1.0, 0, 0, 0])

    def features(self, who, stale=False):
        """What player `who` knows when choosing a shot (own frame, roughly unit scale)."""
        me, opp = self.players[who], self.players[1 - who]
        op, _ = opp.pelvis()
        mine, _ = me.pelvis()
        x = np.zeros(24, np.float32)
        x[0], x[1], x[2] = float(self.serving), (mine[1] - me.HOME_Y) * 5, -(op[1] - opp.HOME_Y) * 5
        x[3] = me.sway_to * 10
        x[4:7] = np.array(opp.canon(opp.blade()[0])) * [1, 2, 1] + [1.4, 0, -1]
        if not self.serving:
            # stale: the ball before the opponent's hit, which older policies were trained on by mistake
            p, v, w = me.observe(*(self.stale if stale else (self.p, self.v, self.w)))
            path, hits = B.predict(p, v, w)
            _, q, u, s = path[-1]
            for t, *state in path:                   # state near the likely strike plane
                if hits and t > hits[0][0] and state[0][0] < -1.4:
                    q, u, s = state
                    break
            x[7:10] = (q[0] + 1.4) * 2, q[1] * 2, (q[2] - 1) * 3
            x[10:13] = np.array(u) / 4
            x[13:16] = np.array(s) / 100
            x[16] = len(hits) > 0
        ready = (0, me.HOME_Y)
        x[17:19], x[19:21] = (me.mid - ready) * 4, (opp.mid - ready) * 4     # each stance, from its ready position
        x[21:23] = opp.com_v[:2] * 2
        x[23] = float(opp.stepping())
        return np.clip(x, -4, 4)

    # -- one point --------------------------------------------------------------
    def play_point(self, server, max_time=40.0):
        """Returns a dict: winner, reason, and one record per shot."""
        d = self.d
        mujoco.mj_resetData(self.m, d)
        for pl in self.players:
            pl.reset()
        mujoco.mj_forward(self.m, d)
        self.server, self.shots, self.falls = server, [], set()
        self.hitter, self.serving = server, True    # who must hit next
        self.bounces, self.held, self.live = 0, True, False
        self.last, self.winner, self.reason, self.net = None, None, None, False
        self.over_at = None
        self.p, self.v, self.w = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self.shot = self.first = self.choose(self, server)
        self._blade = [pl.blade() for pl in self.players]
        step = 0
        while True:
            t = step * self.dt
            self.t = t
            if self.winner is None:
                self._think(t, step)
            elif t > self.over_at + 0.7:
                break
            if t > max_time and self.winner is None:
                self._end(None, "time")
            for pl in self.players:
                pl.control(t, self.dt)
            d.xfrc_applied[:] = 0
            mujoco.mj_step(self.m, d)
            mujoco.mj_kinematics(self.m, d)
            now = [pl.blade() for pl in self.players]
            self._ball(t, now)
            self._blade = now
            d.mocap_pos[0], d.mocap_quat[0] = self.p, self._spin_quat()
            if self.on_step:
                self.on_step(self)
            for i, pl in enumerate(self.players):
                if pl.fallen():
                    self.falls.add(i)
                    if self.winner is None:
                        self._end(1 - i, "fell")
            step += 1
        return dict(winner=self.winner, reason=self.reason, server=server, shots=self.shots, falls=sorted(self.falls))

    def _spin_quat(self):
        w = np.array(self.w)
        dq, out = np.zeros(4), np.zeros(4)
        s = np.linalg.norm(w)
        if s > 1e-6:
            mujoco.mju_axisAngle2Quat(dq, w / s, s * self.dt)
            mujoco.mju_mulQuat(out, dq, self.quat)
            self.quat = out / np.linalg.norm(out)
        return self.quat

    def _think(self, t, step):
        pl = self.players[self.hitter]
        if self.held:
            # The ball rests over the free hand, then a scripted toss starts the serve.
            self.p = pl.canon((-1.42, 0.10 + pl.HOME_Y, 1.00))
            self.v = self.w = (0.0, 0.0, 0.0)
            if step == 0:                           # the server knows the toss: wind up early
                pl.plan(t, (self.p, pl.canon((0.0, 0.0, 2.6)), self.w), self.shot, serve=True, delay=0.5)
            if t > 0.5:
                self.held, self.live, self.v = False, True, (0.0, 0.0, 2.6)
            return
        # Every 40 ms, and every 8 ms just before contact.
        close = pl.t_hit is not None and pl.t_hit - t < 0.12
        if step % (4 if close else 20) == 0:
            pl.replan(t, (self.p, self.v, self.w), self.shot, serve=self.serving, bounced=self.bounces > 0)

    # -- ball -------------------------------------------------------------------
    def _end(self, winner, reason):
        if self.winner is None:
            self.winner, self.reason, self.over_at = (-1 if winner is None else winner), reason, self.t

    def _ball(self, t, now):
        if self.held:
            return
        h = self.dt / SUB
        near = [i for i in (0, 1) if math.dist(self.p, now[i][0]) < 0.25]    # only bats within reach matter
        for k in range(SUB):
            p0 = self.p
            p, v = B.fly(p0, self.v, self.w, h)
            w = self.w
            for i in near:
                res = self._bat(i, now[i], (k + 1) / SUB, p0, p, v, w)
                if res:
                    p, v, w = res
            if p0[0] * p[0] < 0 and self.shots and self.shots[-1]["net"] is None:
                self.shots[-1]["net"] = p[2] - B.NET_TOP - B.R        # height over the net
            if p0[0] * p[0] < 0 and abs(p[1]) < B.HW + B.NET_OVER and B.TABLE_Z < p[2] < B.NET_TOP + B.R:
                self.net = True
                if p[2] > B.NET_TOP:                       # clips the tape and dribbles over
                    v = (0.6 * v[0], 0.8 * v[1], abs(v[2]) * 0.3 + 0.3)
                else:
                    p, v = p0, (-0.1 * v[0], 0.3 * v[1], v[2])
                w = B.mul(w, 0.4)
            if v[2] < 0 and p[2] <= B.TABLE_Z + B.R < p0[2] + 1e-9 and B.on_table(p):
                p, v, w = B.table_bounce(p, v, w)
                self._on_bounce(0 if p[0] < 0 else 1, p)
            if v[2] < 0 and p[2] <= B.R:
                p, v, w = (p[0], p[1], B.R), (0.7 * v[0], 0.7 * v[1], -0.75 * v[2]), B.mul(w, 0.6)
                self._on_floor()
            self.p, self.v, self.w = p, v, w

    def _bat(self, i, now, f, p0, p, v, w):
        """Swept ball vs blade disc. Bat pose is interpolated across the physics step."""
        c1, n1, vel, om = now
        c0, n0, *_ = self._blade[i]
        if abs(p[0] - c1[0]) > 0.3 or abs(p[2] - c1[2]) > 0.3:
            return None
        n = n0 + f * (n1 - n0)
        n /= np.linalg.norm(n)
        c = c0 + f * (c1 - c0)
        cp = c - vel * self.dt / SUB
        s0, s1 = float((np.array(p0) - cp) @ n), float((np.array(p) - c) @ n)
        side = 1.0 if s0 > 0 else -1.0
        if not side * s1 < CLEAR or side * s0 < 0.2 * CLEAR:
            return None
        r = np.array(p) - c
        if np.linalg.norm(r - s1 * n) > BLADE_R + 0.004:
            return None
        normal = tuple(float(x) for x in side * n)
        surf = tuple(float(x) for x in vel + np.cross(om, r - side * B.R * n))
        v2, w2, j = B.bounce(v, w, normal, surf, B.RUBBER)
        if j == (0.0, 0.0, 0.0):
            return None
        p = tuple(float(x) for x in np.array(p) + (CLEAR - side * s1) * side * n)
        # Reaction on the robot, spread over the next physics step.
        self.d.xfrc_applied[self.wrists[i], :3] -= np.array(j) / self.dt
        self._on_hit(i, p, v, w, v2, w2, surf, normal)
        return p, v2, w2

    # -- rules ------------------------------------------------------------------
    def _on_hit(self, i, p, v, w, v2, w2, bat, normal):
        if self.winner is not None or (self.last == i and self.t - self.hit_t < 0.05):
            return
        if i != self.hitter:
            return self._end(1 - i, "double hit")
        if not self.serving and self.bounces == 0:
            return self._end(1 - i, "volley")
        pl = self.players[i]
        k = pl.strike
        self.shots.append(dict(
            player=i, t=self.t, serve=self.serving, plan=self.shot, p=pl.canon(p), v_in=pl.canon(v),
            v=pl.canon(v2), w=pl.canon(w2), bat=pl.canon(bat), face=getattr(pl, "face", 0),
            want_v=k.v_out if k else None, strike=k, t_hit=pl.t_hit, n=pl.canon(normal), want_w=k.w_out if k else None, land=None, ok=False, net=None))
        self.last, self.hit_t, self.own_bounce = i, self.t, self.serving
        self.hitter, self.serving, self.bounces, self.net = 1 - i, False, 0, False
        self.stale = (self.p, self.v, self.w)
        self.p, self.v, self.w = p, v2, w2          # the receiver must see the ball as it leaves the bat
        self.shot = self.choose(self, 1 - i)

    def _on_bounce(self, side, p):
        if self.winner is not None:
            return
        if self.last is None:
            return self._end(1 - self.server, "missed serve")
        if self.own_bounce:                          # a serve touches the server's side first
            self.own_bounce = False
            return None if side == self.last else self._end(1 - self.last, "bad serve")
        if side == self.last:
            return self._end(1 - self.last, "net" if self.net else "short")
        self.bounces += 1
        if self.bounces == 1:
            self.shots[-1].update(land=self.players[self.last].canon(p), ok=True)
        elif self.shots[-1]["serve"]:                # long-serve rule, as in wheelchair play: must leave the end
            self._end(1 - self.last, "short serve")
        else:
            self._end(self.last, "not returned")

    def _on_floor(self):
        if self.winner is not None:
            return
        if self.last is None:
            self._end(1 - self.server, "missed serve")
        elif self.bounces:
            self._end(self.last, "not returned")
        else:
            self._end(1 - self.last, "net" if self.net else "out")

    # -- game -------------------------------------------------------------------
    def play_game(self, to=11, verbose=True):
        self.score, self.points = [0, 0], 0
        while True:
            total = sum(self.score)
            server = (total // 2 if total < 2 * (to - 1) else total) % 2
            r = self.play_point(server)
            if r["winner"] >= 0:
                self.score[r["winner"]] += 1
            if verbose:
                print(f"{self.score[0]:2d}-{self.score[1]:<2d}  rally {len(r['shots']):2d}  {r['reason']}", flush=True)
            if max(self.score) >= to and abs(self.score[0] - self.score[1]) >= 2:
                return list(self.score)
