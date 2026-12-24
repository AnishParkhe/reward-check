# Optimisation

Measured with the same command before and after.

| Step | Measured | Before | After | Change | What was done |
|---|---|---|---|---|---|
| Faster | wall time, median | 0.68 s | 0.101 s | -85% | Cached pose states, so a repeat run loads neither MuJoCo nor numpy; no visual meshes or GL for scoring; fork instead of spawn for the sandbox |
| More efficient | CPU time of all processes, median | 0.666 s | 0.1 s | -85% | Same changes: the poses are computed once |
| Fewer resources | peak resident memory of the largest process | 220.93 MiB | 23.08 MiB | -90% | A cached run holds only the interpreter, PyYAML and reward-check |
| Less space on the PC | installed footprint: site-packages of a fresh venv, base install | 126903544 bytes | 85969605 bytes | -32% | Depend on mujoco-core instead of the mujoco metapackage (no viewer or web assets); GL packages moved to the [render] extra |

## How these were measured

`python3 scripts/measure.py` reproduces them. Baseline: commit `25e7085`, the last one before any
optimisation. Machine: 2 vCPU cloud VM (x86_64, Linux 6.18.44-fc-v5705),
Python 3.13.18. Timings are medians of 8 rounds of 3 runs, baseline and current
alternating; memory is the maximum seen. Timings on this shared VM vary between sessions, so compare
the two columns rather than the absolute values.

Commands (`BASE` is a `git archive 25e7085` extraction; the current code gets the baseline's seven
walk poses through `--keyframes`, so both score identical inputs):

```sh
# before, run in BASE
python3 -m reward_check score --stage walk --no-color BASE/examples/walk_reward_swapped_legs.py
# after, run in this checkout
python3 -m reward_check score --keyframes BASE/reward_check/keyframes/walk.yaml --no-color BASE/examples/walk_reward_swapped_legs.py
```

"After" is a repeat run, with the pose states cached. The first run, or any run after the keyframes
change, computes them again:

| command | cache | wall | CPU | peak memory |
|---|---|---|---|---|
| same seven poses | empty | 0.267 s | 0.264 s | 60.5 MiB |
| same seven poses | filled | 0.101 s | 0.100 s | 23.1 MiB |
| current sixteen walk poses | empty | 0.270 s | 0.271 s | 60.4 MiB |
| current sixteen walk poses | filled | 0.100 s | 0.100 s | 23.7 MiB |

## Rendering

Added later, so it has its own baseline: commit `0b8d505`, which rendered with shadow maps.
Both sides run the same command on the same sixteen poses (it exits 1 because the reward has red
flags):

```sh
MUJOCO_GL=egl python3 -m reward_check score --stage walk --no-color \
    examples/llm/walk_reward_haiku.reply.md --render /tmp/g.png
```

| `--render`, 16 walk tiles | before | after | change |
|---|---|---|---|
| wall time, median of 8 | 6.02 s | 2.66 s | -56% |
| CPU time, median of 8 | 8.98 s | 3.25 s | -64% |

The thumbnails lost their cast shadows; a grey spot under a foot now shows that it is on or near the
floor. Rendering here is software EGL, so a machine with a GPU will see different times.

## Disk space

| what is measured | before | after | change |
|---|---|---|---|
| install footprint, base | 126,903,544 bytes | 85,969,605 bytes | -32.3% |
| install footprint, with `[render]` | 147,313,148 bytes | 115,863,140 bytes | -21.3% |
| files tracked by git | 205,402 bytes | 215,175 bytes | +4.8% |

Installed with `python -m venv --without-pip` then `pip --python <venv> install <source>[extra]`, summing
every file in `site-packages` (compiled bytecode included). The Go1 model (10 MB) is separate and
unchanged. Packages in the base install, before: glfw-2.11.1, mujoco-4.2.0, mujoco-core-4.2.0, mujoco-studio-4.2.0, mujoco-studio-wasm-4.2.0, numpy-2.5.5, pyopengl-4.0.0, pyyaml-6.0.5, websockets-17.4.
After: mujoco-core-4.2.0, numpy-2.5.5, pyyaml-6.0.5. Versions are whatever pip resolved on the day.

"Tracked files" is the size of the repository's files; the current figure includes every pose, test
and feature added since the baseline. Running the tool also writes `__pycache__` in the checkout
and a few tens of kilobytes of cached states under `~/.cache/reward-check`.

## Training and the local model (0.3.0, 2026-12-24)

Measured on the same kind of machine as above (2 CPU cores, no GPU), with `tools`-style child-process
timing (wall and CPU time, peak memory).

| step | metric | before | after | what changed |
|---|---|---|---|---|
| speed | environment steps per second, one simulation, random actions | 1,765 | 4,870 | `state_from_data` builds the reward's `State` from the simulation's own data, with joint and site indices looked up once, instead of copying qpos/qvel into a new `MjData` and calling `mj_forward` every step (2.8x) |
| efficiency | wall time for 100,000 PPO training steps | 64.5 s (2 simulations) | 49.3 s (4 simulations) | 4 simulations in subprocesses keep both cores busy while PPO updates; CPU time also fell from 41.7 s to 27.9 s |
| resources | peak memory of the local model server (Qwen2.5-Coder-7B) | 6,257 MB, killed by the 8 GB machine's limit (4-bit file, weight repacking on) | 5,287 MB (3-bit file, repacking off, smaller batches, flash attention) | `scripts/serve_local_llm.py` turns off llama.cpp's weight repacking, which kept a second copy of the weights on this AMX CPU |
| size | one trained policy on disk | 1,131,862 B (`policy.zip`) | 374,038 B (`actor.pt`) | `train` also saves the network alone; `play` uses it when `policy.zip` (which includes the optimiser state, needed only to resume) is absent. `trained/` ships only `actor.pt` |

Replaying both shipped policies from `actor.pt` gives the same episodes as from `policy.zip`
(checked on 5 episodes each).
