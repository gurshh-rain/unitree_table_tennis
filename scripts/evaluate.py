"""Play points in parallel and report how the robots do.  python scripts/evaluate.py --points 60"""
import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from ttennis.match import Match
from ttennis.policy import Chooser, load


def work(job):
    seed, n, a, b = job
    m = Match(seed=seed, choose=Chooser([load(p) if p else None for p in (a, b)]))
    return [m.play_point(i % 2) for i in range(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--a", help="policy .npz for player A (default: random baseline)")
    ap.add_argument("--b", help="policy .npz for player B")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = time.time()
    per = -(-a.points // a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        res = sum(ex.map(work, [(a.seed + s, per, a.a, a.b) for s in range(a.workers)]), [])
    shots = [s for r in res for s in r["shots"]]
    falls = sum(len(r["falls"]) for r in res)
    ral = np.array([len(r["shots"]) for r in res])
    print(f"{len(res)} points, {len(shots)} shots, {time.time() - t:.0f} s")
    wins = [sum(r["winner"] == i for r in res) for i in (0, 1)]
    print(f"A wins {wins[0]}, B wins {wins[1]}  (A {wins[0] / max(1, sum(wins)):.0%})")
    for i in (0, 1):
        mine = [s for s in shots if s["player"] == i and not s["serve"]]
        net = [100 * s["net"] for s in mine if s["net"] is not None and s["ok"]]
        print(f"{'AB'[i]} returns: {np.mean([s['ok'] for s in mine]):.0%} land in, median {np.median(net):.0f} cm over the net")
    print("endings", dict(Counter(r["reason"] for r in res)))
    print(f"falls (including just after a point): {falls} = {falls / len(shots):.1%} per shot")
    print(f"rally length mean {ral.mean():.1f}  median {np.median(ral):.0f}  max {ral.max()}")
    for name, sel in (("serves", True), ("returns", False)):
        x = [s for s in shots if s["serve"] == sel]
        if not x:
            continue
        ok = [s for s in x if s["ok"]]
        print(f"{name}: {len(ok)}/{len(x)} land in")
        k = [s for s in x if s["want_v"]]
        ev = np.median([np.linalg.norm(np.subtract(s["v"], s["want_v"])) for s in k])
        ew = np.median([np.linalg.norm(np.subtract(s["w"], s["want_w"])) for s in k])
        sp = np.array([s["w"][1] for s in x])
        print(f"   error vs plan (median): {ev:.2f} m/s, {ew:.0f} rad/s;  topspin rad/s "
              f"p5/50/95 {np.percentile(sp, [5, 50, 95]).round()};  ball {np.median([np.linalg.norm(s['v']) for s in x]):.1f} m/s")
        net = [100 * s["net"] for s in ok if s["net"] is not None]
        if net:
            print(f"   height over the net, cm p10/50/90 {np.percentile(net, [10, 50, 90]).round()}")
        if ok:
            el = [np.hypot(s["land"][0] - s["plan"].x, s["land"][1] - s["plan"].y) for s in ok]
            print(f"   landing error median {np.median(el):.2f} m")
