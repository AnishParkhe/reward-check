# Optimisation

Every figure in the first table comes from `python scripts/measure.py` (about 10 minutes on 2 CPU
cores; its raw output for the run quoted here is [`docs/measurements.json`](docs/measurements.json)),
run on an otherwise idle Linux machine with 2 cores and no GPU on 2026-12-24. Each "before" is built
into the script, so no old commits are needed to reproduce it. CPU time is the whole machine's busy
time from `/proc/stat`, so the simulation worker processes are counted; peak memory is the largest
summed resident memory of the command's whole process tree.

| step | measured | before | after | change | what changed |
|---|---|---|---|---|---|
| faster | environment steps per second (best of 3 runs of 3,000 random actions) | 1,685 | 4,721 | 2.8x | The reward's `State` is read from the simulation's own data with joint and site indices looked up once (`state_from_data`), instead of copying qpos/qvel into a new `MjData` every step; term names are validated once and only values are converted after that |
| more efficient | wall time for 100,000 PPO training steps | 88.2 s | 61.2 s | -31% | 8 simulations in worker processes instead of 2, and PyTorch limited to one thread per process |
| more efficient | CPU time for the same run, whole machine | 110.3 s | 91.2 s | -17% | PyTorch's default thread pool competed with the simulation workers for the same two cores |
| fewer resources | peak memory replaying one episode | 345 MB | 254 MB | -26% | `play` runs the network with numpy from plain tensors (`actor.pt`) and arrays (`obs_norm.npz`) instead of loading Stable-Baselines3, its PPO object and two pickles; it also takes 30% less time (3.4 s to 2.4 s) |
| less space | one trained policy, as needed for replay | 1,133,820 B | 190,215 B | -83% | `policy.zip` holds the critic, the optimiser state and pickled metadata, needed only to resume; `trained/` ships the acting network and normaliser alone |

## Trade-offs, not wins

- **Training memory.** 8 simulations peak at 2,414 MB for the whole process tree, against 891 MB
  with 2 (4: 1,399 MB at 67.6 s; 12: 3,430 MB at 57.0 s). 12 was 7% faster than 8 in this run and 9%
  slower in an independent re-run (47.6 s for 8, 51.7 s for 12), so it is within noise and costs 1 GB
  more; 8 is the default. On a machine with little memory use `--envs 4`.
- **Figures below this point** are one-off observations, not produced by `measure.py`: the re-run
  numbers come from an independent reviewer's run (not saved), the model-server memory from the
  kernel's out-of-memory log and `ps` at the time, and the install sizes from fresh virtual
  environments measured by hand.
- **Run-to-run spread.** Training wall times varied by up to about 25% between runs on the same
  machine (61.2 s here, 47.6 s in the re-run for 8 simulations), so read the training rows as
  direction and rough size; the re-run gave -36% wall and -24% CPU for the same comparison.
- **The local model.** The 4-bit Qwen2.5-Coder-7B file peaked at 6,257 MB in llama.cpp and was killed
  by the 8 GB machine's memory limit (with weight repacking on, which is the llama.cpp default on
  this AMX CPU). The runs in `examples/llm-local/` used the 3-bit file with repacking off, which
  peaked at about 5.3 GB. That is a quality trade-off as well as a memory one: the 3-bit file is a
  coarser copy of the same model. Logged from the kernel's out-of-memory messages and `ps`, not by
  `measure.py`, which does not need the model.
- **Installed size** (site-packages of a fresh virtual environment, including pip, Python 3.13): the
  scoring install is 96,723,276 bytes (about 97 MB), 126,616,811 with `[render]`. The training install
  is about 1.2 GB (1,208,992,361 bytes of site-packages with CPU PyTorch,
  Stable-Baselines3, Gymnasium and `[render]`), almost all of it PyTorch.
- **Repository.** The two animated WebP clips in `docs/` are the largest files (0.9 and 1.1 MB): the
  checkered floor, which makes turning and drift visible, costs compression, and quality 30 instead
  of 55 saved only 27%. The MP4 versions are not committed (`scripts/make_compare.py` rebuilds them).
  Each shipped policy is about 190 KB.

## What was not reduced

The scoring path from 0.2 (state cache, `mujoco-core` instead of `mujoco`) is unchanged. Its earlier
before/after table was measured against commits that are not in this repository's history, so it is
not repeated here.
