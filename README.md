# reward-check

Score an LLM-written reward function on hand-posed Unitree Go1 keyframes before any RL training.

The idea comes from a task in three stages: a simulated Go1 tips up onto its front legs, holds a
handstand, then walks on its front legs, each stage with its own reward function written by an LLM.
A wrong reward (a flipped sign, front and back legs mixed up, one term drowning out the rest) normally
shows up only after a training run. reward-check puts the robot into a few right and wrong poses,
scores each with the reward, and checks that the poses rank the way a person would rank them.

**No training happens in this repo.** A reward that passes has to be ported by hand into a training
environment (for example MuJoCo Playground's Go1 environment), with its `s.` fields mapped to that
simulator's state. Passing does not show that a reward will train well; failing shows that it ranks
some poses wrongly.

![Walk poses scored by a reward with front and back legs swapped](docs/walk_swapped_legs.png)

Front legs are orange and back legs blue. A red border marks a pose ranked too high; amber marks a
pose it beats or ties with. A grey spot marks a foot on the floor (dark) or near it (faint). The
image is written by:

```sh
reward-check score --stage walk examples/walk_reward_swapped_legs.py --render docs/walk_swapped_legs.png
```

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

If the `reward-check` script is not on PATH, `python3 -m reward_check` does the same. The model is
found through `--model-dir`, then `$REWARD_CHECK_GO1`, then the cache directory.

The install depends on `mujoco-core`, which is MuJoCo without the viewer (on Python 3.10, where it
is not available, on `mujoco` 3.x). If the environment already has a MuJoCo older than 4.0 on
Python 3.11 or newer, upgrade it (`pip install -U mujoco`) or use a fresh virtual environment, since
both packages install the same `mujoco` module.

Disk footprint (fresh virtual environment, Linux, Python 3.13): about 86 MB of installed packages, or
116 MB with `[render]`, plus 10 MB for the model. Details are in [OPTIMIZATION.md](OPTIMIZATION.md).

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
```

`run` also accepts `--openai-url URL --model NAME` for any OpenAI-compatible
`/v1/chat/completions` server, sending `OPENAI_API_KEY` if it is set. `--ollama-url` changes the
Ollama address (default `http://localhost:11434`). No paid API is needed. Both clients are tested
against a local mock server, not a real model.

Each attempt is saved in `runs/<time>-<stage>/attempt-<k>/`. With `--rounds` above 1 the model is
shown the failed flags, which include pose names and scores, so it can fit its reward to these poses.
A pass after several rounds is weaker evidence than a pass on the first.

Stages are `tip_up`, `hold` and `walk`. `reward-check poses --stage walk` lists a stage's poses.

The `.py` files in `examples/` are hand-written, not LLM output: a correct reward for each stage and
three walk rewards with a deliberate bug each (`swapped_legs`, `pitch_sign`, `speed_swamps`).
[`examples/llm/`](examples/llm) holds two unedited LLM replies and what the check says about them.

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

Each pose is a single snapshot chosen by hand. Step poses carry joint velocities: the lifted foot
swings while the planted leg moves so that its foot does not slide. Handstands are placed with the
centre of mass over the front feet, but nothing here simulates whether the robot can get into or hold
any of them.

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
pip install -e '.[test]'
reward-check fetch-model
pytest -q
python3 scripts/measure.py      # the speed, memory and size figures in OPTIMIZATION.md (uses pip)
```

Rendering uses EGL on headless Linux; the render tests are skipped where it is unavailable.

## Credits and licences

- This project: MIT, see [LICENSE](LICENSE).
- [MuJoCo](https://github.com/google-deepmind/mujoco): Apache-2.0.
- Unitree Go1 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
  BSD-3-Clause, Unitree Robotics. Fetched at a pinned commit, not vendored. The images in `docs/`
  are renders of it.
- The idea of having an LLM write reward code and then checking it comes from Eureka:
  <https://arxiv.org/abs/2310.12931>.
