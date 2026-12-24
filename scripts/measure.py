"""Reproduce the figures in OPTIMIZATION.md. Run it on an otherwise idle Linux machine:

    python scripts/measure.py            # about 10 minutes on 2 cores
    python scripts/measure.py --quick    # fewer steps, for a smoke test

Every "before" is built into this script (no old commits are needed):
  speed       environment steps per second; before = the State rebuilt from a fresh MjData copy and
              every term name re-sanitised on every step (how 0.3.0-dev did it)
  efficiency  wall time and whole-machine CPU time of PPO training; before = 2 simulations with
              PyTorch's default thread count (the first default), after = the current default
  resources   peak memory of replaying a policy; before = Stable-Baselines3 loading policy.zip and
              vecnormalize.pkl, after = `reward-check play` (numpy network, no pickles)
  size        bytes of one trained policy; before = policy.zip, after = actor.pt + obs_norm.npz
CPU time comes from /proc/stat (all processes on the machine), so subprocess workers are counted;
peak memory is the largest summed resident memory of the command's whole process tree.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "-m", "reward_check"]
REWARD = ROOT / "examples" / "tip_up_reward_good.py"


def busy_cpu_seconds():
    with open("/proc/stat") as f:
        fields = [int(x) for x in f.readline().split()[1:]]
    idle = fields[3] + fields[4]
    return (sum(fields[:8]) - idle) / os.sysconf("SC_CLK_TCK")


def tree_rss_mb(pid):
    """Summed resident memory of pid and all its descendants."""
    children = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(int(entry))
            except (OSError, ValueError, IndexError):
                pass
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        todo += children.get(p, [])
        try:
            with open(f"/proc/{p}/status") as f:
                total += next(int(line.split()[1]) for line in f if line.startswith("VmRSS"))
        except (OSError, StopIteration):
            pass
    return total / 1024


def measure(command, env=None):
    """(wall s, whole-machine CPU s, peak tree MB) of one run."""
    cpu0, t0 = busy_cpu_seconds(), time.perf_counter()
    proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **(env or {})},
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    peak = [0.0]

    def watch():
        while proc.poll() is None:
            peak[0] = max(peak[0], tree_rss_mb(proc.pid))
            time.sleep(0.2)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    _, err = proc.communicate()
    watcher.join()
    if proc.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))} failed:\n{err.decode()[-2000:]}")
    return time.perf_counter() - t0, busy_cpu_seconds() - cpu0, peak[0]


SPEED = r"""
import json, sys, time, numpy as np
import reward_check.train as T
from reward_check.state import make_state
from reward_check.sandbox import _score, validate
code = open(sys.argv[1]).read()
if sys.argv[2] == "before":
    import builtins, types
    from reward_check.sandbox import BUILTINS, MATH
    ns = {"__builtins__": {n: getattr(builtins, n) for n in BUILTINS}, "math": types.SimpleNamespace(**MATH)}
    exec(validate(code), ns)
    def slow(c):
        return lambda s: _score(ns["reward"], s)["terms"]
    T.load_reward = slow
    T.state_from_data = lambda m, d: make_state(m, d.qpos.copy(), d.qvel.copy())
env = T.make_env_class()(code, "tip_up")
env.reset(seed=0)
rng = np.random.default_rng(0)
best = 0
for _ in range(3):
    t = time.perf_counter()
    for i in range(3000):
        _, _, done, trunc, _ = env.step(rng.uniform(-1, 1, 12))
        if done or trunc:
            env.reset()
    best = max(best, 3000 / (time.perf_counter() - t))
print(json.dumps(best))
"""

OLD_PLAY = r"""
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import reward_check.train as T
out = sys.argv[1]
code = open(out + "/reward.py").read()
Env = T.make_env_class()
env = Env(code, "tip_up")
norm = VecNormalize.load(out + "/vecnormalize.pkl", DummyVecEnv([lambda: Env(code, "tip_up")]))
norm.training = False
ppo = PPO.load(out + "/policy.zip", device="cpu")
obs, _ = env.reset(seed=100)
for _ in range(400):
    a, _ = ppo.predict(norm.normalize_obs(obs[None]), deterministic=True)
    obs, r, done, trunc, _ = env.step(a[0])
    if done or trunc:
        break
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--json", help="also write the raw numbers here")
    args = ap.parse_args()
    steps = args.steps or (20_000 if args.quick else 100_000)
    rows, raw = [], {}

    speed = {}
    for which in ("before", "after"):
        out = subprocess.run([sys.executable, "-c", SPEED, str(REWARD), which], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        speed[which] = json.loads(out.stdout)
    raw["env_steps_per_s"] = speed
    rows.append(("speed", "environment steps per second (best of 3 x 3000)", f"{speed['before']:,.0f}",
                 f"{speed['after']:,.0f}", f"{speed['after'] / speed['before']:.1f}x"))

    configs = [("2 simulations, default torch threads", ["--envs", "2"], {"REWARD_CHECK_TORCH_THREADS": "0"}),
               ("4 simulations, 1 torch thread", ["--envs", "4"], {}),
               ("8 simulations, 1 torch thread (default)", ["--envs", "8"], {}),
               ("12 simulations, 1 torch thread", ["--envs", "12"], {})]
    work = Path(tempfile.mkdtemp(prefix="reward-check-measure-"))
    training = {}
    for name, extra, env in configs:
        out = work / name.split(",")[0].replace(" ", "_")
        training[name] = measure([*CLI, "train", "--stage", "tip_up", str(REWARD), "--out", str(out),
                                  "--steps", str(steps), "--overwrite", *extra], env)
    raw["training"] = {k: dict(zip(("wall_s", "cpu_s", "peak_mb"), v)) for k, v in training.items()}
    before, after = training[configs[0][0]], training[configs[2][0]]
    rows.append(("efficiency", f"wall time for {steps:,} training steps", f"{before[0]:.1f} s",
                 f"{after[0]:.1f} s", f"{after[0] / before[0] - 1:+.0%}"))
    rows.append(("efficiency", "CPU time, whole machine", f"{before[1]:.1f} s", f"{after[1]:.1f} s",
                 f"{after[1] / before[1] - 1:+.0%}"))
    rows.append(("(trade-off)", "peak memory while training, whole process tree", f"{before[2]:.0f} MB",
                 f"{after[2]:.0f} MB", f"{after[2] / before[2] - 1:+.0%}"))

    folder = work / "8_simulations"
    old = measure([sys.executable, "-c", OLD_PLAY, str(folder)])
    new = measure([*CLI, "play", str(folder), "--episodes", "1"])
    raw["play"] = {"before": old, "after": new}
    rows.append(("resources", "peak memory replaying one episode", f"{old[2]:.0f} MB", f"{new[2]:.0f} MB",
                 f"{new[2] / old[2] - 1:+.0%}"))
    rows.append(("resources", "wall time replaying one episode", f"{old[0]:.1f} s", f"{new[0]:.1f} s",
                 f"{new[0] / old[0] - 1:+.0%}"))

    zipped = (folder / "policy.zip").stat().st_size
    slim = (folder / "actor.pt").stat().st_size + (folder / "obs_norm.npz").stat().st_size
    raw["policy_bytes"] = {"before": zipped, "after": slim}
    rows.append(("size", "one trained policy for replay", f"{zipped:,} B", f"{slim:,} B",
                 f"{slim / zipped - 1:+.0%}"))

    print("| step | measured | before | after | change |\n|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print("\nall training configurations:")
    for name, (wall, cpu, peak) in training.items():
        print(f"  {name}: {wall:.1f} s wall, {cpu:.1f} s CPU, {peak:.0f} MB peak")
    if args.json:
        Path(args.json).write_text(json.dumps(raw, indent=1))


if __name__ == "__main__":
    main()
