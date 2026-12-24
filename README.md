# reward-check

Check an LLM-written reward function on hand-posed Unitree Go1 keyframes, then train it in MuJoCo with PPO
and see whether the check was right.

The idea comes from a task in three stages: a simulated Go1 tips up onto its front legs, holds a
handstand, then walks on its front legs, each stage with its own reward function written by an LLM.
A wrong reward (a flipped sign, front and back legs mixed up, one term drowning out the rest) normally
shows up only after a training run. reward-check puts the robot into a few right and wrong poses,
scores each with the reward, and checks that the poses rank the way a person would rank them.

The check takes a second or two. `reward-check train` then trains the Go1 in MuJoCo with PPO on the
reward, and `reward-check play` replays and measures the result, so the check's prediction can be
compared with what a policy actually learns.

## Results: what a local model wrote, what the check said, what PPO learned

**The local model.** Qwen2.5-Coder-7B (3-bit GGUF, llama.cpp on 2 CPU threads, no cloud API) wrote a
reward for each stage through `reward-check run`, in up to 3 attempts (shown its flags after each failed one),
first with the original prompt and again with a neutral format example (the original example was a
standing reward with a "stay level" term, which the model copied). No reward passed in either run,
and seeing the flags did not help: the flag count stayed the same across each stage's 3 attempts,
except the first walk run, whose first two replies crashed and whose third had 25 red flags. Every reply and
flag list is in [`examples/llm-local/`](examples/llm-local).

![A trained policy holding a handstand on the Go1's front legs](docs/hero_handstand.jpg)

**Five PPO runs** of 3 million steps each (8 simulations, seed 0, about 22 minutes each on 2 CPU cores),
then replayed 5 times without exploration noise (`reward-check play trained/<name>`; the numbers
below are from each folder's `play.json`):

![tip_up: hand-written reward on the left, the local model's on the right](docs/tip_up_compare.webp)

| run | check | what the policy does (5 episodes of 8 s) |
|---|---|---|
| tip_up, hand-written reward ([`trained/tip_up_hand_written`](trained/tip_up_hand_written)) | passes | Back feet off the floor for 7.1–7.3 of the 8 s, though a front shin also touches down 15–18% of the time: it often rests on its folded front legs. Once up, pitch median 49–54° (lowest 23°; 40° or more for 80–86% of that time). Never falls. **Turns 440–517°** (no term in the reward or the poses is about turning) and travels 0.5–0.7 m sideways, ending 0.1–0.7 m from where it started |
| tip_up, local model's reward ([`trained/tip_up_local_qwen7b`](trained/tip_up_local_qwen7b), trained with `--allow-failing`) | fails (it ranks standing above tipping up) | Never tips up: pitch stays between −8° and 8°. It still gets its back feet up for 7.5 s, by balancing **level** on its front feet with the back legs tucked (a back shin touches down 3–5% of the time), turning less than 30° and ending 1.4–1.7 m from the start. Its reward pays for exactly that. Before training, the check said it ranks standing above tipping up ([`check_before_first_training.json`](trained/tip_up_local_qwen7b/check_before_first_training.json), 5 red flags); it did not predict this posture, because no pose showed it. After the run a `level_back_legs_tucked` pose was added, and the check now flags this reward for it too (`check.json`) |
| hold, hand-written reward ([`trained/hold_hand_written`](trained/hold_hand_written)) | passes | Holds the handstand for the full 8 s in every episode, pitch 61–79° (median 69°), never falls. Not still, although this is the only reward with a turning penalty (−0.2 × angular speed, all axes, yaw included) and a drift penalty: **turns 138–270°**, covers 3.2–3.4 m of floor, 2.2–2.5 m of it sideways, and ends 1.4–2.5 m from the start |
| walk, hand-written reward, first try ([`trained/walk_first_try`](trained/walk_first_try)) | passes | **Does not walk.** It tips up, then folds over and scrapes around in a circle on its shins and thighs: on its front feet alone for only 1.1–1.4 s, a back thigh on the floor 37% of the time, 4.7–5.3 m of path. It turns 126–346° and ends 0.4–0.65 m from the start in 4 episodes, 2.8 m in the fifth. It earns 4.0–4.4 per step, about half of what the reward gives the stepping poses (8.5 in place, 9.1 forward), so the reward and the check ranked it correctly: training got stuck in a poor solution |
| walk, warm start ([`trained/walk_warm_start`](trained/walk_warm_start)): started from the hold policy, episodes end if a thigh, shin or hip touches the floor (`--init-from`, `--end-on-leg-contact`) | passes | **Still does not walk; it runs in circles.** It stays in the handstand for all 8 s (pitch 69–77°) with nothing but feet on the floor and never lifts a front foot: sliding both front feet along the floor, it **turns 736–749° (two full circles)** and moves 3.7 m in the direction its nose points, yet ends 4–10 cm from where it started. The walk reward pays for speed in the direction the robot faces, and nothing asks for a straight line, so circling earns that speed without going anywhere. About 8.0 per step: more than a planted handstand (7.5), less than a step (9.1) |

![tip_up, hand-written reward: six frames from 0 to 4 s, with pitch](docs/tip_up_filmstrip.jpg)

![hold, walk first try, walk warm start](docs/hold_walk.webp)

![Reward per step during training for both walk runs](docs/walk_training.png)

![Top-down paths: the warm-start walk circles twice and ends 7 cm from where it started](docs/paths.png)

(`python scripts/plot_paths.py`: the first evaluation episode of each run, all at the same scale.
The other stills, and the demo video made for the write-up, come from `scripts/media/`.)

**Baseline.** Holding every joint at the start pose (`reward-check play <run> --zero-actions`,
results in [`trained/baselines/`](trained/baselines)) scores 391–396 on tip_up (it just stands:
0 s on the front feet) against 1,521–1,531 for the trained policy. On hold and walk, which start in
a handstand, it falls after 1.4–2.7 s.

**What this shows.** For this one reward, the check's red flag was right: it never produced a
tip-up, and the posture the policy found instead is now a keyframe, so a reward that pays for that
posture fails the check before training. That is one rejected reward, against rewards I wrote by hand
while looking at the same poses, with one seed each: an example, not a measured hit rate. Passing
the check is necessary, not sufficient: the walk reward passed and does prefer stepping, yet one
policy got stuck in a poor solution and the other found a way to earn speed without travelling.
All four policies trained on hand-written rewards turned a lot, including the hold policy, whose reward
penalises turning. No walk or tip_up pose differs in yaw rate, and a single snapshot cannot show
turning or circling over time.

**What this does not show.** Walking on the front legs: not achieved here. Untried remedies include
penalising yaw rate (which the policy can observe) in the walk reward, or adding heading to the
observation and paying for speed along a fixed direction, longer runs,
more seeds, and a gait term (a foot-swing phase). One seed per run. The hand-written rewards have no
smoothness or motor-effort terms, so the motions are fast, spinning and sliding, not something to
run on a real Go1. Everything is in simulation.

To make the five runs yourself (about 2 hours on 2 cores; 3 million steps, 8 simulations and seed 0
are the defaults), in this order, since the last one starts from the hold run's full files (the
folders in `trained/` ship only the acting network, which `--init-from` cannot use):

```sh
reward-check train --stage tip_up examples/tip_up_reward_good.py --out policies/tip_up_hand_written
reward-check train --stage tip_up examples/llm-local/original_prompt/tip_up/attempt-1.reply.md \
    --allow-failing --out policies/tip_up_local_qwen7b
reward-check train --stage hold examples/hold_reward_good.py --out policies/hold_hand_written
reward-check train --stage walk examples/walk_reward_good.py --out policies/walk_first_try
reward-check train --stage walk examples/walk_reward_good.py --out policies/walk_warm_start \
    --init-from policies/hold_hand_written --end-on-leg-contact
```

Each run's `run.json` records its seed, settings and library versions; results will be close to, not
identical with, the shipped ones on other machines.

The clips are built by [`scripts/make_compare.py`](scripts/make_compare.py), which also writes MP4
versions (both commands are in its docstring). Exact numbers vary a little between CPUs, because
400 steps of contact dynamics amplify tiny floating-point differences; the ranges above are from the
machine that trained them, and the tests check the behaviour within tolerances.

## Install

Needs Python 3.10 or newer, and git (used by `fetch-model`). Tested on Linux with Python 3.11, 3.12
and 3.13; 3.10 is not tested.

```sh
git clone https://github.com/AnishParkhe/reward-check
cd reward-check
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[render]'      # drop [render] if thumbnails are not needed
reward-check fetch-model        # downloads the Go1 model into ~/.cache/reward-check
```

For training, install PyTorch for your platform first (CPU is enough, and the CPU wheel is much
smaller: `pip install torch --index-url https://download.pytorch.org/whl/cpu`), then
`pip install -e '.[train,render]'`.

If the `reward-check` script is not on PATH, `python3 -m reward_check` does the same. The model is
found through `--model-dir`, then `$REWARD_CHECK_GO1`, then the cache directory.

The install depends on `mujoco-core`, which is MuJoCo without the viewer (on Python 3.10, where it
is not available, on `mujoco` 3.x). If the environment already has a MuJoCo older than 4.0 on
Python 3.11 or newer, upgrade it (`pip install -U mujoco`) or use a fresh virtual environment, since
both packages install the same `mujoco` module.

Disk footprint (fresh virtual environment, Linux, Python 3.13, measured 2026-12-24): about 97 MB of
installed packages, 127 MB with `[render]`, and about 1.2 GB with `[train,render]` and CPU PyTorch
(almost all of it PyTorch), plus 10 MB for the model. Details are in [OPTIMIZATION.md](OPTIMIZATION.md).

Computed pose states are cached in `~/.cache/reward-check/states` (override the folder with
`$REWARD_CHECK_CACHE`), so scoring a stage for the second time does not load MuJoCo or numpy. The
cache key covers the keyframe file, `go1.xml`, the package version and the code that computes states.

## Quick start

```sh
# 1. Print the prompt to paste into any LLM
reward-check prompt --stage walk "back legs in the air, weight on the front feet, creep forward"

# 2. Score a reward file, or a whole saved LLM reply
reward-check score --stage walk examples/walk_reward_good.py --render grid.png --json report.json

# 3. Ask a local model, score what it writes, and send the flags back up to 3 times
reward-check run --stage walk --ollama qwen2.5-coder:7b --rounds 3 "walk on the front legs"

# 4. Train on a reward that passed (PPO in MuJoCo), then watch it
reward-check train --stage tip_up examples/tip_up_reward_good.py --out policies/tip_up --steps 3000000 --envs 4
reward-check play --stage tip_up policies/tip_up --video tip_up.mp4
```

`train` runs the check first and refuses a reward that fails it (`--allow-failing` trains anyway and
says so; that is how `trained/tip_up_local_qwen7b` was made). The training folder gets:

| file | what it is |
|---|---|
| `run.json` | stage, seed, simulations, steps, seconds, library versions, the reward's sha256 |
| `reward.py`, `check.json` | the reward and what the check said about it |
| `history.jsonl` | mean return and episode length after each PPO update |
| `actor.pt`, `obs_norm.npz` | the acting network and the observation normaliser, as plain tensors and arrays: all `play` needs |
| `policy.zip`, `vecnormalize.pkl` | everything `--resume` needs. These are pickles: use them with `--resume` or `--init-from` only from folders you made yourself |

Progress is saved every 100,000 steps and on Ctrl-C. With `--resume`, `--steps` is the number of
additional steps, on top of what the folder already has. A folder that already holds a run needs
`--resume` (same stage and reward) or `--overwrite`. `--init-from FOLDER` starts a new run from another
run's network (how `trained/walk_warm_start` began from hold), and `--end-on-leg-contact` also ends
an episode when a thigh, shin or hip touches the floor (recorded in `run.json`, and used by `play`). `--envs` (default 8) is the number of parallel
simulations; on a small machine use 4 (see OPTIMIZATION.md for the memory each uses).

An episode is 8 s at 50 Hz from the stage's start pose (`tip_up`: standing; `hold` and `walk`: a
handstand keyframe) with small random joint offsets, and ends early if the trunk touches the floor.
The policy sets the 12 joint targets around that pose. Training is for the three built-in stages; a
custom `--keyframes` file can be scored but not trained on.

During training the reward runs in the same process, millions of times. It must pass the same
restricted-Python rules as `score` (no imports, no while loops, no dunder access), but it has no
timeout or memory limit there, so score a reward before training it. Term values are clipped to
±50 and NaN counts as 0.

`play` replays a run without exploration noise and prints, per episode: return, falls, time on the
front feet alone and how long it took to get there, pitch on the front feet (min, median, max, share
at 40° or more), net turn, distance travelled and how much of it was in the direction the nose
points, front-foot lift-offs (steps), lowest head height, and which other body parts touched the
floor. It takes the stage from `run.json`, refuses a reward that is not the one trained on, and
writes nothing unless given `--json` or `--video`. It runs the folder's `reward.py`, so replay only folders you
trust; it never opens the pickles.

Each attempt is saved in `runs/<time>-<stage>/attempt-<k>/`, with the server, model and sampling
settings in `runs/<time>-<stage>/settings.json` (`--temperature` sets the sampling temperature). With
`--rounds` above 1 the model is shown the failed flags, which include pose names and scores, so it
can fit its reward to these poses. A pass after several rounds is weaker evidence than a pass on the
first.

Stages are `tip_up`, `hold` and `walk`. `reward-check poses --stage walk` lists a stage's poses.

The `.py` files in `examples/` are hand-written, not LLM output: a reward for each stage that
passes the check (the walk one did not train into walking, see Results) and three walk rewards with a
deliberate bug each (`swapped_legs`, `pitch_sign`, `speed_swamps`).
[`examples/llm-local/`](examples/llm-local) holds a local model's unedited replies and what the check
said about each.

## Demo

`reward-check score --stage walk examples/walk_reward_swapped_legs.py` (exit code 1):

```text
stage: walk

pose                      role    total  top terms
--------------------------------------------------
handstand_step_left       good     3.32  tip +2.50  forward +0.60  back_legs_up +0.22
handstand_step_right      good     3.32  tip +2.50  forward +0.60  back_legs_up +0.22
handstand_step_backward   bad      3.32  tip +2.50  forward +0.60  back_legs_up +0.22
stand                     bad      3.00  front_support +3.00
handstand_hop             bad      2.82  tip +2.50  back_legs_up +0.32
handstand_step_in_place   good     2.72  tip +2.50  back_legs_up +0.22
handstand_planted         good     2.50  tip +2.50
back_legs_low             bad      2.50  tip +2.50
handstand_rushing         bad      2.32  tip +2.50  too_fast -1.00  forward +0.60
handstand_step_reversing  bad      2.12  tip +2.50  forward -0.60  back_legs_up +0.22
handstand_rocking         bad      2.10  tip +2.50  spin -0.40
handstand_shallow         bad      1.61  tip +1.61
over_vertical             bad      1.05  tip +2.50  past_vertical -1.45
falling_forward           bad     -0.45  tip +2.50  too_fast -1.50  past_vertical -1.45
headstand                 bad     -0.50  head_on_floor -3.00  tip +2.50
nose_down                 bad     -1.28  head_on_floor -3.00  tip +1.72

FLAGS
  WRONG ORDER: stand (3.00) beats handstand_planted (2.50)
  WRONG ORDER: back_legs_low (2.50) ties with handstand_planted (2.50), within the 0.046 margin
  WRONG ORDER: handstand_hop (2.82) beats handstand_planted (2.50)
  WRONG ORDER: handstand_step_backward (3.32) ties with handstand_step_left (3.32), within the 0.046 margin
  WRONG ORDER: handstand_step_backward (3.32) ties with handstand_step_right (3.32), within the 0.046 margin
  WRONG ORDER: stand (3.00) beats handstand_step_in_place (2.72)
  HINT: looks like front and back legs are swapped: exchanging the front and back leg data fixes every ordering
  UNUSED (0 on every pose): step, swing
```

With `--render` the same command draws the poses with their scores:

![Walk poses scored by a reward with front and back legs swapped](docs/walk_swapped_legs.png)

Front legs are orange and back legs blue. A red border marks a pose ranked too high; amber marks a
pose it beats or ties with. A grey spot marks a foot on the floor (dark) or near it (faint). The
image is written by:

```sh
reward-check score --stage walk examples/walk_reward_swapped_legs.py --render docs/walk_swapped_legs.png
```

## The reward function

```python
def reward(s):
    return {"term_name": 1.0, "another_term": -0.5}   # total = sum of the terms
```

`s` is a read-only snapshot. Legs are `FR`, `FL` (front) and `RR`, `RL` (rear).

| field | type, unit | meaning |
|---|---|---|
| `trunk_pitch` | float, rad | 0 = level, positive = nose DOWN; 1.571 = nose straight down, larger = tipped past vertical |
| `trunk_roll` | float, rad | 0 = level, positive = right side down |
| `trunk_height` | float, m | height of the trunk centre above the floor (about 0.27 standing) |
| `head_height` | float, m | height of a point at the front of the head above the floor, 0 = on it |
| `foot_height` | dict, m | keys 'FR', 'FL', 'RR', 'RL' (Front/Rear, Right/Left): clearance under each foot, 0 = touching the floor |
| `foot_contact` | dict of bool | same keys; True when foot_height < 0.01 |
| `base_lin_vel` | (vx, vy, vz), m/s | trunk velocity in the world frame; +x is forward |
| `base_ang_vel` | (wx, wy, wz), rad/s | trunk angular velocity in the trunk frame; +wy = nose moving down, +wx = right side moving down |
| `joint_pos` | dict, rad | keys '<leg>_hip_joint' (abduction), '<leg>_thigh_joint', '<leg>_calf_joint' (knee) |
| `joint_vel` | dict, rad/s | same keys as joint_pos |
| `upright` | float, -1 to 1 | z component of the trunk's up axis; 1 = level, 0 = vertical |

Pitch is **positive nose-down**, so a handstand is near +1.2 to +1.6 rad.

The code is untrusted, so it is checked before it runs. Only `math` may be imported; there are no
`while` loops, classes, `try` or `with`, no names starting with `__`, and only an allow-list of
attributes and builtins. It then runs in a separate process with a time limit (`--timeout`, default
5 s) and, on Linux, a memory limit. This guards against an LLM's accidents. It is not a security
sandbox for hostile code.

## What gets flagged

| flag | meaning |
|---|---|
| `WRONG ORDER` | an expected ordering fails, or a pose reaches the best pose's score |
| `ERROR` | the reward raised, two terms share a name, or a term is NaN, infinite or not a number |
| `SWAMPED` | one term is over 80% of the magnitude on most poses and alone decides the ranking, or removing one oversized term leaves no pose ranked the wrong way round |
| `HINT` | swapping front and back leg data, or negating pitch, fixes the inverted orderings |
| `UNUSED` | (warning only) terms with the same value on every pose |

A pose must beat another by a margin of **1% of the spread between the highest and lowest total**
(at least 0.000001). Anything closer is reported as a tie and fails. Ties alone never produce a hint.

Exit codes: `0` no red flags, `1` red flags, `2` error (bad file, rejected code, timeout, wrong or
missing model, unreachable server), `130` interrupted.

## What the poses can catch

For the correct example of each stage, the tests flip the sign of every term, and separately remove
every term, and require a failure each time. All are caught: `tip_up` (7 terms), `hold` (8) and
`walk` (10).

That covers those particular terms, not every possible mistake. Only the orderings written in the
keyframe files are checked, and a term about something no two poses differ in (yaw rate, sideways
velocity and abduction angles in `walk`) shows up as `UNUSED` and goes untested. Some orderings are
judgement calls: the step poses move at 0.3 m/s, so a reward aiming much slower will rank standing
still above them.

A reward whose every pose scores below 0 gets a yellow `ALL NEGATIVE` warning: training ends an
episode when the robot falls, so with only penalties, falling early can pay.

Each pose is a single snapshot chosen by hand. Step poses carry joint velocities: the lifted foot
swings while the planted leg moves so that its foot does not slide. Handstands are placed with the
centre of mass over the front feet; whether the robot can get into or hold them is what `train` tests.

## Keyframes

The built-in stages are YAML files in `reward_check/keyframes/`. To check a stage of your own, copy
one and pass it with `--keyframes my_stage.yaml` in place of `--stage` (works with `score`, `run`,
`poses` and `prompt`). The file is validated and mistakes are reported by pose and field.

```yaml
stage: my_stage              # letters, digits, _ and -
description: What the robot should do.    # goes into the LLM prompt
poses:
  - name: handstand
    role: good               # good or bad (shown in the output)
    description: Still handstand, both front feet down.
    pitch_deg: 70            # positive = nose down; roll_deg is optional
    legs:                    # [hip abduction, thigh, calf] in radians
      FR: [0, -0.25, -1.5]
      FL: [0, -0.25, -1.5]
      RR: [0, 2.3, -1.8]
      RL: [0, 2.3, -1.8]
    plant: [FR, FL]          # feet that stand on the floor
    # airborne: 0.08         # optional: metres off the floor, for hops
    # vel: {lin: [0.3, 0, 0], ang: [0, 0, 0], joints: {FL_thigh_joint: -2.0}}
  - name: stand
    role: bad
    legs: {FR: [0, 0.9, -1.8], FL: [0, 0.9, -1.8], RR: [0, 0.9, -1.8], RL: [0, 0.9, -1.8]}
    plant: [FR, FL, RR, RL]
expect:
  - [handstand, ">", stand]  # the first must score clearly higher
best: [handstand]            # one of these must score highest
```

Trunk height is not entered by hand: the pose is lowered until the lowest planted foot touches the
floor (with `plant: []`, the lowest body part). Joint angles outside the model's ranges and body
parts below the floor are reported. Look at the result with
`reward-check poses --keyframes my_stage.yaml --render poses.png`.

To see the other built-in stages: `reward-check poses --stage hold --render hold.png`.

## Development

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu   # the training tests need it
pip install -e '.[test]'
reward-check fetch-model
pytest -q                       # includes replaying every policy in trained/ against its play.json
python3 scripts/measure.py      # the figures in OPTIMIZATION.md (about 10 minutes, idle machine)
```

The same tests run on GitHub Actions for Python 3.11 to 3.13.

Rendering uses EGL on headless Linux; the render tests are skipped where it is unavailable.

## Credits and licences

- This project: MIT, see [LICENSE](LICENSE).
- [MuJoCo](https://github.com/google-deepmind/mujoco): Apache-2.0.
- Unitree Go1 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
  BSD-3-Clause, Unitree Robotics. Fetched at a pinned commit, not vendored. The images in `docs/`
  are renders of it.
- Training uses [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT) and
  [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (MIT). The local model,
  [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), is Apache-2.0
  and is not included here.
- Having an LLM write reward code follows work such as Eureka, which refines rewards from training
  feedback; the keyframe check before any training is this project's own step:
  <https://arxiv.org/abs/2310.12931>.
