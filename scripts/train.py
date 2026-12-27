"""Self-play PPO on tactics. One action per stroke; the reward is for winning the point,
plus a little for every shot that lands.

python scripts/train.py --minutes 20
Opponents: the current policy (both sides learn), past snapshots, earlier policies (--league) and the random baseline.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

from ttennis.match import Match
from ttennis.policy import HID, N_ACT, N_OBS, Chooser, load, save, to_shot

_match = None
# Reward: every shot that lands, the point won, the point lost. Raise LAND for longer, friendlier rallies;
# raise WIN and LOSE for more ruthless play.
LAND, WIN, LOSE = 0.1, 0.6, 0.6
LAMBDA = 0.6              # how far credit for a point reaches back past the critic


def rollout(job):
    """Play points; return the learner's decisions as (obs, act, reward, last) plus stats."""
    global _match
    seed, params, learners, n = job
    if _match is None:
        _match = Match(seed=seed)
    m = _match
    m.rng = np.random.default_rng(seed)
    for p in m.players:
        p.rng = m.rng
    data, won, rally, reasons = [], [], [], []
    for i in range(n):
        log = []
        m.choose = Chooser(params, sample=True, log=log)
        r = m.play_point((seed + i) % 2)
        rally.append(len(r["shots"]))
        won.append(r["winner"])
        reasons.append(r["reason"])
        hits = {0: 0, 1: 0}
        for s in r["shots"]:
            hits[s["player"]] += 1
        for who in learners:
            mine = [(x, a) for w, x, a in log if w == who]
            landed = [s["ok"] for s in r["shots"] if s["player"] == who]
            # The last decision may be for a ball that never came (the point ended first).
            mine = mine[:max(1, hits[who] + (r["winner"] == 1 - who and r["reason"] in
                                            ("not returned", "missed serve", "volley")))]
            for k, (x, a) in enumerate(mine):
                last = k == len(mine) - 1
                z = 0.0 if not last or r["winner"] < 0 else (WIN if r["winner"] == who else -LOSE)
                z += LAND * (k < len(landed) and landed[k])
                if last and who in r["falls"]:
                    z -= 0.3                        # falling is bad even when the point is already over
                if not x[0]:                        # keep the ball low: up to -0.1 for a high return
                    z -= to_shot(a, True).low - 0.06
                data.append((x, a, z, last))
    return data, won, rally, reasons


def main():
    import torch
    import torch.nn as nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--points", type=int, default=24, help="points per worker job")
    ap.add_argument("--out", default=str(ROOT / "policies/selfplay.npz"))
    ap.add_argument("--init", help="start from this policy (.npz); older, smaller networks are extended")
    ap.add_argument("--league", nargs="*", default=[], help="earlier policies (.npz) to practise against")
    ap.add_argument("--std", type=float, default=0.5, help="initial exploration")
    ap.add_argument("--lr", type=float, default=7e-4)
    a = ap.parse_args()
    league = [load(p) for p in a.league]
    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)

    def mlp(out):
        return nn.Sequential(nn.Linear(N_OBS, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh(), nn.Linear(HID, out))

    pi, vf = mlp(N_ACT), mlp(1)
    with torch.no_grad():
        pi[4].weight *= 0.05
        # Start near the baseline: middle of the table, medium pace, little spin.
        pi[4].bias[:] = torch.tensor([0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0])
        vf[4].weight *= 0.1
    if a.init:
        old = load(a.init)
        with torch.no_grad():
            pi[4].weight[:] = 0.0
            pi[0].weight[:, :] *= 0.3
            for layer, w, b in ((pi[0], "w1", "b1"), (pi[2], "w2", "b2"), (pi[4], "w3", "b3")):
                n, m = old[w].shape
                layer.weight[:n] = 0.0              # old units ignore the new inputs at first
                layer.weight[:n, :m] = torch.tensor(old[w], dtype=torch.float32)
                layer.bias[:n] = torch.tensor(old[b], dtype=torch.float32)
            if len(old["b3"]) < N_ACT:
                raise SystemExit("--init needs a policy with the same actions")
            if "low" not in old:
                pi[4].weight[2], pi[4].bias[2] = 0.0, 0.0       # that action used to be the flight time
    logstd = torch.full((N_ACT,), float(np.log(a.std)))
    logstd[5:7] -= float(np.log(3.0))        # small changes of standing position: each one can cost a step and a fall
    logstd = nn.Parameter(logstd)
    opt = torch.optim.Adam([*pi.parameters(), *vf.parameters(), logstd], lr=a.lr)

    def params():
        d = {k: v.detach().numpy().astype(np.float64).copy() for k, v in zip(
            ("w1", "b1", "w2", "b2", "w3", "b3"), pi.parameters())}
        d["fresh"] = np.ones(1)             # sees the ball after the opponent's hit
        d["low"] = np.ones(1)               # this policy aims by height over the net
        d["logstd"] = logstd.detach().numpy().astype(np.float64).copy()
        return d

    past, it, seed, start = [], 0, 1000, time.monotonic()
    with ProcessPoolExecutor(a.workers) as ex:
        while time.monotonic() - start < 60 * a.minutes:
            cur, jobs, kinds = params(), [], []
            for j in range(a.workers):
                kind = ("self", "self", "past", "league", "league", "base", "self")[j % 7]
                if kind == "league" and not league:
                    kind = "past"
                opp = cur if kind == "self" else None if kind == "base" else league[(it // 2 + j) % len(league)] if kind == "league" else (
                    past[rng.integers(len(past))] if past else None)
                me = (it + j) % 2
                pair = [opp, opp]
                pair[me] = cur
                jobs.append((seed, pair, (0, 1) if kind == "self" else (me,), a.points))
                kinds.append((kind, me))
                seed += a.points
            res = list(ex.map(rollout, jobs))
            data = [d for r in res for d in r[0]]
            X = torch.tensor(np.array([d[0] for d in data]), dtype=torch.float32)
            A = torch.tensor(np.array([d[1] for d in data]), dtype=torch.float32)
            with torch.no_grad():
                V = vf(X)[:, 0].numpy()
            adv, g = np.zeros(len(data), np.float32), 0.0
            for i in range(len(data) - 1, -1, -1):          # GAE, no discount within a point
                _, _, z, last = data[i]
                nxt = 0.0 if last else V[i + 1]
                g = z + nxt - V[i] + (0.0 if last else LAMBDA * g)
                adv[i] = g
            ret = torch.tensor(adv + V)
            adv = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-6))
            dist = lambda x: torch.distributions.Normal(pi(x), logstd.exp())
            with torch.no_grad():
                old = dist(X).log_prob(A).sum(-1)
            for _ in range(8):
                for idx in torch.randperm(len(X)).split(128):
                    lp = dist(X[idx]).log_prob(A[idx]).sum(-1)
                    ratio = (lp - old[idx]).exp()
                    warm = 0.0 if it < 4 else 1.0         # let the critic learn before the policy moves
                    loss = -warm * torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.25) * adv[idx]).mean()
                    loss = loss + 0.5 * (vf(X[idx])[:, 0] - ret[idx]).pow(2).mean() - 0.0 * logstd.sum()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), logstd], 0.5)
                    opt.step()
                with torch.no_grad():
                    if (old - dist(X).log_prob(A).sum(-1)).mean() > 0.03:
                        break
                logstd.data.clamp_(-3.5, 0.0)
            it += 1
            if it % 5 == 1:
                past.append(params())
                save(params(), a.out)
            base, lg = ([w == me for (k, me), r in zip(kinds, res) if k == want for w in r[1]] for want in ("base", "league"))
            rally = np.mean([x for r in res for x in r[2]])
            print(f"it {it:3d}  {time.monotonic() - start:5.0f} s  decisions {len(data):4d}  rally {rally:.1f}  "
                  f"vs baseline {np.mean(base):.2f}  league {np.mean(lg) if lg else np.nan:.2f}  std {np.exp(logstd.detach().numpy()).round(2)}", flush=True)
    save(params(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
