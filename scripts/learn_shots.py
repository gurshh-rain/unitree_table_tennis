"""Learn to predict how shots turn out, from the robots' own games.
python scripts/learn_shots.py --minutes 5 --rounds 2 --out policies/tactics.npz"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import drill
from ttennis import ball as B
from ttennis import tactics as T
from ttennis.match import Match
from ttennis.policy import Chooser, load

SHORTEST = 0.45         # closest to the net a shot may be aimed, m
HIGHEST = 0.22          # highest over the net, m: a safe way out when stretched


def play(job):
    """Rows of (inputs, landed, returned, returned again); -1 = never happened."""
    seed, secs, par, rival, chance = job                # rival: an older policy to practise against, or None for itself
    log, other = [], Chooser([load(rival)] * 2, sample=True) if rival else None
    side = seed % 2

    def choose(m, who):
        if other and who != side:
            return other(m, who)
        if m.serving:
            return T.serve(m.rng)
        f = m.features(who)
        c = T.candidates(m.rng, T.N_TRY, SHORTEST, HIGHEST)
        k = 0
        if par is not None and m.rng.random() > 0.35:          # later rounds: mostly good shots, some random ones
            k = int(np.argmax(T.value(par, T.inputs(f, c)) + 0.04 * m.rng.gumbel(size=len(c))))
        s = T.as_shot(c[k])
        log.append((s, T.inputs(f, c[k:k + 1])[0]))
        return s

    m, rows, n, t0 = Match(seed=seed, choose=choose), [], 0, time.monotonic()
    swapped, real, rng = {}, B.bounce, np.random.default_rng(seed)       # shot number -> would the real shot have landed?

    def bounce(v, w, normal, surf, props):
        out = real(v, w, normal, surf, props)
        i = 0 if m.p[0] < 0 else 1
        if (props is not B.RUBBER or out[2] == (0.0, 0.0, 0.0) or m.winner is not None or m.serving or i != m.hitter
                or m.bounces == 0 or rng.random() > chance):
            return out
        c = m.players[i].canon
        f = drill.feed(rng, c(m.p), rng.uniform(4.5, 10))       # now and then a clean, often hard, ball instead
        if f is None:
            return out
        swapped[len(m.shots)] = drill.lands(c(m.p), c(out[0]), c(out[1]))
        return c(f[0]), c(f[1]), out[2]
    B.bounce = bounce
    while time.monotonic() - t0 < secs:
        log.clear()
        swapped.clear()
        r = m.play_point(n % 2)
        n += 1
        shots, known = r["shots"], {id(s): x for s, x in log}
        ok = [bool(swapped.get(i, s["ok"])) for i, s in enumerate(shots)]
        for i, s in enumerate(shots):
            if id(s["plan"]) in known:
                rep = -1 if not ok[i] or i in swapped else float(i + 1 < len(ok) and ok[i + 1])
                nxt = -1 if rep != 1 or i + 1 in swapped else float(i + 2 < len(ok) and ok[i + 2])
                rows.append((known[id(s["plan"])], float(ok[i]), rep, nxt))
    return rows


def fit(x, y, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test = rng.random(len(x)) < 0.15
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    a, b = np.flatnonzero(~test), np.flatnonzero(test)
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    bce, best, keep = nn.BCEWithLogitsLoss(), 1e9, None
    # Situations with the opponent out of position are rare but matter most: show them more often.
    odds = 1.0 + 3.0 * ((np.abs(x[a, 2]) / 5 > 0.1) | (np.abs(x[a, 20]) / 4 > 0.1))
    odds /= odds.sum()
    for ep in range(120):
        for i in np.array_split(rng.choice(a, len(a), p=odds), max(1, len(a) // 128)):
            opt.zero_grad()
            bce(net(X[i])[:, 0], Y[i]).backward()
            opt.step()
        with torch.no_grad():
            e = float(bce(net(X[b])[:, 0], Y[b]))
        if e < best:
            best, bad, keep = e, 0, [p.detach().numpy().astype(float).copy() for p in net.parameters()]
        else:
            bad += 1
            if bad > 12:
                break
    p = y[b].mean().clip(1e-3, 1 - 1e-3)
    guess = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return keep, best, guess


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5, help="playing time per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--attack", type=float, default=1.0, help="worth of a winner; near 0.5 = patient, 1 = goes for it")
    ap.add_argument("--pounce", type=float, default=0.4, help="extra worth of a winner while the opponent is out of position")
    ap.add_argument("--vary", type=float, default=0.02, help="how freely it picks among good shots")
    ap.add_argument("--league", nargs="*", default=[], help="older policies (.npz) to practise against")
    ap.add_argument("--feed", type=float, default=0.25, help="share of shots replaced by clean drill balls")
    ap.add_argument("--init", help="start from this tactics file")
    ap.add_argument("--rows", help="add to this earlier data (.rows.npz)")
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--out", default="policies/tactics.npz")
    a = ap.parse_args()
    par, rows, seed = load(a.init) if a.init else None, [], a.seed
    if a.rows:
        rows = [(q[:-3], *q[-3:]) for q in np.load(a.rows)["rows"]]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in range(a.rounds):
            # half the games against itself, half against the league
            rivals = [a.league[(i // 4 + r) % len(a.league)] if a.league and i % 4 > 1 else None
                      for i in range(a.workers)]
            for o in ex.map(play, [(seed + i, 60 * a.minutes, par, rivals[i], a.feed) for i in range(a.workers)]):
                rows += o
            seed += a.workers
            x = np.array([q[0] for q in rows])
            new = dict(tactics=np.ones(1), attack=np.array(a.attack), vary=np.array(a.vary), pounce=np.array(a.pounce), shortest=np.array(SHORTEST), highest=np.array(HIGHEST))
            for k, name in enumerate(T.NAMES, 1):
                y = np.array([q[k] for q in rows])
                w, err, guess = fit(x[y >= 0], y[y >= 0])
                for key, v in zip(("w1", "b1", "w2", "b2", "w3", "b3"), w):
                    new[f"{name}_{key}"] = v.T if v.ndim == 2 else v
                print(f"round {r + 1}  {name:5s} n {int((y >= 0).sum()):5d}  yes {y[y >= 0].mean():.0%}  "
                      f"error on unseen shots {err:.3f} (always guessing the average: {guess:.3f})", flush=True)
            par = new
            np.savez(a.out, **par)
            np.savez(Path(a.out).with_suffix(".rows.npz"), rows=np.array([np.r_[q] for q in rows]))
    print("saved", a.out)
