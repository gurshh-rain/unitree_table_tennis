# Humanoid table tennis

Two simulated Unitree G1 humanoids play table tennis against each other in MuJoCo, with real spin, footwork and balance.

<p align="center">
  <a href="media/match_v14.mp4"><img src="media/match_v14.webp" width="720" alt="Two humanoid robots playing a table tennis match in simulation"></a>
</p>
<p align="center"><em>Six points between two copies of the current version. Click for the full-quality video.<br>The ball's trail is red for topspin and blue for backspin.</em></p>

- **Physics:** the ball has drag, spin and friction. The robots keep to their real joint torque limits, balance on their own feet, and can fall.
- **Learned tactics:** three small networks, trained on the robots' own games, choose where, how hard and with what spin to hit.
- **Planned movement:** a planner works out each stroke and step, and a controller keeps the robot balanced. No human motion data is used.
- **Results:** rallies average about 14 shots, and about 2% of returns miss the table.

**Contents:** [Getting started](#getting-started) · [How it works](#how-it-works) · [Details](#details) · [Simplifications](#simplifications) · [Credits](#credits)

## Getting started

```sh
git clone https://github.com/gurshh-rain/unitree_table_tennis.git
cd unitree_table_tennis
conda env create -f environment.yml
conda activate table_tennis
```

**Watch a match** (on macOS the live window needs `mjpython`; elsewhere use `python`):

```sh
mjpython scripts/play.py --a policies/tactics.npz --b policies/tactics.npz
```

**Record a video:**

```sh
python scripts/play.py --a policies/tactics.npz --b policies/tactics.npz --video media/match.mp4 --points 4
```

`--a` and `--b` choose the tactics for each side. Leave one out to give that side the random baseline.

**Other scripts:**

| command | what it does |
|---|---|
| `python scripts/evaluate.py --points 210` | Match statistics, played in parallel |
| `python scripts/drill.py` | Receiving drill: speeds, spins and placements |
| `python scripts/tune.py --minutes 12 --out tune.npz` | Tunes about 50 player settings at once in the drill |
| `python -m pytest -q tests` | Runs the tests |

**Relearn the tactics** (about 16 minutes):

```sh
NET=0.15 python scripts/learn_shots.py --minutes 5 --rounds 3 --attack 0.5 --pounce 0.4 --vary 0.005 \
    --league policies/selfplay_v1.npz policies/tactics_v6.npz
```

## How it works

| layer | file | what it does |
|---|---|---|
| Ball | `ttennis/ball.py` | Drag, Magnus force, and impulse bounces with friction. Spin only comes from the bat or table gripping the ball. |
| Shot solver | `ttennis/stroke.py` | Takes a landing point, height over the net and spin, and inverts the bat impact to get the bat angle and velocity. |
| Player | `ttennis/player.py` | Predicts the ball from noisy measurements, picks a strike point (forehand or backhand), solves the arm IK, steps if that gives a better hit, swings, and balances. |
| Match | `ttennis/match.py` | Runs the physics and the rules: serve, let-free net contacts, double bounce, scoring to 11. |
| Tactics | `ttennis/tactics.py`, `scripts/learn_shots.py` | Before each return, compares 300 possible shots (target, height, spin, bat speed, where to stand next) and plays one of the best. |

## Details

### Tactics

**Choosing a shot.** Three small networks, learned from the robots' own games, predict whether a shot will land, whether the
opponent will return it, and whether the player will then reach the reply. `--attack` in `learn_shots.py` sets what a winner is
worth: the higher it is, the shorter the rallies. Shots may land as close as 45 cm to the net
(`SHORTEST`), because short, low balls are the hardest to return. A quarter of the shots in the learning games are
replaced by clean, often hard, balls (`--feed`), so the robots learn how to answer them. Serves are backhand, random and
moderate, so they open the rally and don't win it. `policies/tactics.npz` is the current version, `tactics_v1.npz` to `tactics_v8.npz` are the ones before.
The current version is patient: a winner is worth no more than a rally that goes on (`attack` 0.5) unless the opponent is out of position (`pounce`).
Rallies average about 13 shots, against 5 for `tactics_v8.npz` (`attack` 0.6), and the two are equally strong (234-238 head to head).
It was refitted on three sets together: the ordinary games below, games with short corner balls, and patient games.
`tactics_v8.npz` was learned from two sets of games together: ordinary ones (`NET=0.15`), and ones with many balls to the weak spots
(`WIDE=0.5 SHORT=0.3 NET=0.15`, `--feed 0.35`). The second set alone made it receive better but win less; `--rows` adds earlier data.
With the player changes of the same day it wins 61% of points against the version before. It may aim up to 22 cm over the net (`HIGHEST`).

**Older policies** (`selfplay*.npz`, `rally_start.npz`, made with `scripts/train.py`) still play. They were trained with a bug: they
saw the ball as it was before the opponent's hit. They keep that input so that comparisons are fair. `selfplay_v1.npz` plays
slow, high backspin balls that die near the net.

**What is learned and what is not.** Only the tactics are learned: which shot to play and where to stand. The strokes come from a planner
and the balance from a controller. Nothing is learned from human motion.

### Movement

**The robots** use the MuJoCo Menagerie G1 with its joint torque limits. The pelvis is free, so they
really balance, and they can fall.

**The swing** has two parts: a move to a wind-up pose that is clear of the body, then a short stroke through
the ball. Later ball measurements only nudge the end of the stroke.

**Footwork:** the robots step in any direction: back for deep balls, forward for short ones, sideways or
diagonally. Before each return, the player compares forehand and backhand, each from where it stands and after a
step, and steps only if the stroke is enough better to be worth it (`STEP_COST` in `player.py`). To move forward or back it pushes its weight
that way before lifting a foot, so a 30 cm move back takes up to 3.5 s. Between strokes they
return to the ready position. `WANDER` lets the tactics pick another place, but that made receiving worse. The baseline drifts back to the middle.

The ready position is 6 cm to the backhand side (`HOME_Y`), because the ball takes only about 0.6 s to arrive and the backhand
reaches less far. If no stroke is within reach yet, the robot starts moving anyway (`CHASE`). It avoids backhands across
the body and cramped forehands (`AWKWARD`), and waits 0.36 s after a stroke before stepping (`REST`), which prevents most falls.

**Changing corners:** the networks see how far each target is from the opponent. While the opponent is 8 cm or more out of position,
a winner counts for more (`pounce`), so they attack. That is not always the open corner: while the opponent is hurrying back,
playing behind them often works better.

**Powerful balls:** after a ball over 10 m/s a robot waits 12 cm further back (`POWER`, `DEEP`). This made no measurable difference to returns.

**Corners:** the robots stand in a crouch (`CROUCH`). Standing taller, a leg can't reach the floor at the end of a wide step, and the robot tips.
For a wide ball with no time for both feet they lunge: one foot out up to 27 cm (`LUNGE_MAX`), hit, then close up. If a ball is out of reach,
they step towards it and stretch the bat out anyway (`_chase`).

**Balls near the net:** for these the robot takes a quick step in (`DASH_*`): it pushes hard, lifts the foot once the body has enough
speed for the length of the step, and drives towards the landing spot. The pelvis gets about 16 cm forward in 0.6 s, twice as far as with an
ordinary step. The planner knows how far the body will have got (`DASH_CURVE`, measured; refit it if you change the step), and the reply is
played higher and with less topspin (`SAFE_LOW`, `SAFE_TOP`). A ball that never comes closer than about 57 cm from the end of the table is out of reach.

**Short balls that run out to a corner:** they stay playable for about a second, so the robot lunges to the side twice in a row (`DOUBLE_T`), 54 cm in a
second, and prefers contacts at which its body isn't moving fast (`MOVING_COST`). It returns about 54% of them (50% before) and reaches 66% (60%);
`NETWIDE=1 python scripts/drill.py` practises them. Balls that need 30 cm or more to the side and 20 cm forward at once are out of reach. A real diagonal lunge
was tried: it reaches no more balls and spoils more strokes.

**Keeping it out of the net:** most net balls came from two situations: a backhand reached forward across the body (the wrist can't turn far enough, so the
bat faces too far down), and strokes played on the move or at full forward stretch (the bat comes through too slowly). The planner now works out
where the ball would really go with the angle and speed the arm can manage and avoids strokes that would pass under 6 cm over the net (`NET_COST`, `NET_ROOM`),
asks for more bat speed on the move (`SLOW`), and gives the weak wrist motor less of the stroke (`WRIST_USE`, `WRIST_ACC`). Returns into the net
or short fell from 2.7% to 1.7%. Aiming higher did not help.

**Where the body will be:** the planner predicts how far a step to the side will have carried the body by contact (`SIDE_CURVE`, measured; refit it
if you change the step), counting from when the step really starts. In the last 0.1 s it follows the body's movement but not its turning, which is a wobble
from the swing.

### Receiving and returning

**Receiving:** `scripts/drill.py` replaces every shot with a clean ball of known speed, spin and placement. `WIDE` and `SHORT` (environment
variables) set the share of corner balls and of short, slow ones. The robots return about 74% of the default mix, which is much harder than a match, and about 55% of the balls furthest to either side.
`NET` sets the share landing 20 to 50 cm from the net: they return about 64% of those. `scripts/tune.py` varies about 50 player settings together over hundreds of short
drills and fits the effect of each. The arm solver starts from a library of known poses if it gets stuck.

**Low balls:** returns are aimed by height over the net (5 to 16 cm), and the pace follows from that: the flatter the
shot, the faster it has to be. Aiming much lower than about 10 cm puts more balls into the net. Serves bounce close
to the net on the server's side so that they stay low too.

**Hard and soft:** the tactics pick a bat speed limit from 1.6 to 3.2 m/s per shot. Harder shots miss more, because the arm is less
accurate at speed. A shot that would need more speed gives up spin first, then passes a little higher.

**House rule:** a serve must run off the end of the table, as in wheelchair table tennis. One that bounces twice on the
receiver's side loses the point. The robots are about 1.3 m tall and can't reach a short serve on a full-size table.

## Simplifications

- One full step covers up to 16 cm in about half a second, a lunge 27 cm. The robots roam up to 30 cm back, 12 cm forward (24 cm for a ball near the net) and 50 cm
  sideways (62 cm for a wide ball), and always face the table. They regain balance before stepping, and steps land up to 9 cm off target. Very wide or fast balls are still winners.
- The swing is planned around the body and table, and the arm collides with the body if it gets there anyway.
  Brief contact still happens, in well under 0.1% of sampled moments.
- The bat is fixed to the hand. The serve toss is scripted: the ball starts in the air near the free hand.
- The ball passes through robot bodies. Only the bats, table, net and floor touch it.
- Ball position, velocity and spin are measured with small random noise, not seen by a camera.
- Bat and table bounce coefficients are plausible values, not fitted to a real bat.
- `CALIBRATION` in `player.py` corrects the average swing error. Refit it if you change `GAINS` or the arm.

## Credits

G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Unitree, BSD-3-Clause,
licence in `assets/unitree_g1/`).
