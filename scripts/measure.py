#!/usr/bin/env python3
"""Reproduce the figures in OPTIMIZATION.md.

Linux with headless EGL (for the rendering row); needs git, REWARD_CHECK_GO1 or a fetched model, and network access for pip (the install
footprint is measured in fresh virtual environments).

Compares the last commit before the optimisation work with the files in this checkout, on the
same seven walk poses and the same reward file, alternating the two so that machine drift
affects both alike. The rendering row compares the last commit that rendered with shadow maps
with this checkout, on the same command.
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BASELINE = "25e7085"
RENDER_BASELINE = "0b8d505"
ROUNDS, RUNS = 8, 3
ROOT = Path(__file__).resolve().parents[1]
DEMO = "python3 -m reward_check score {stage} --no-color {reward}"

# Runs one command in a fresh interpreter so that its resource usage counts only that command.
PROBE = """
import json, resource, subprocess, sys, time
start = time.perf_counter()
code = subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL).returncode
wall = time.perf_counter() - start
used = resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps([code, wall, used.ru_utime + used.ru_stime, used.ru_maxrss]))
"""


def run_once(command, cwd, env):
    out = subprocess.run([sys.executable, "-c", PROBE, *command.split()], cwd=cwd, env=env,
                         capture_output=True, text=True, check=True).stdout
    code, wall, cpu, peak_kib = json.loads(out)
    if code != 1:  # the demo reward has red flags, so 1 is the right answer
        raise SystemExit(f"expected exit 1, got {code}: {command}")
    return wall, cpu, peak_kib


def summarise(samples):
    wall, cpu, peak = zip(*samples)
    return statistics.median(wall), statistics.median(cpu), max(peak)


def footprint(source, extra, work):
    """Bytes in site-packages after installing `source` into a fresh environment without pip."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", work], check=True)
    python = Path(work) / "bin" / "python"
    subprocess.run([sys.executable, "-m", "pip", "--python", python, "install", "--quiet",
                    f"{source}{extra}"], check=True, capture_output=True)
    site = next(Path(work, "lib").glob("python*/site-packages"))
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file() and not f.is_symlink())
    packages = sorted(d.name.removesuffix(".dist-info").replace("_", "-")
                      for d in site.glob("*.dist-info"))
    return total, [p for p in packages if not p.startswith("reward-check")]


def checkout_copy(destination):
    """The files git knows about, so that the install does not write into the checkout."""
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.splitlines()
    for name in names:
        if (ROOT / name).is_file():
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, destination / name)
    return destination


def tracked_bytes(commit=None):
    """Size of the files git tracks: no .git, caches or build output."""
    if commit:
        listing = subprocess.run(["git", "ls-tree", "-r", "-l", commit], cwd=ROOT, check=True,
                                 capture_output=True, text=True).stdout
        return sum(int(line.split()[3]) for line in listing.splitlines())
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.splitlines()
    return sum((ROOT / n).stat().st_size for n in names if (ROOT / n).is_file())


def extract(commit, destination):
    destination.mkdir(parents=True)
    archive = subprocess.run(["git", "archive", commit], cwd=ROOT, check=True,
                             capture_output=True).stdout
    subprocess.run(["tar", "x", "-C", str(destination)], input=archive, check=True)
    return destination


def render_times(work, env):
    """Median wall and CPU time of scoring the walk stage and writing its thumbnail grid."""
    old = extract(RENDER_BASELINE, Path(work) / "render-baseline")
    reward = ROOT / "examples" / "llm" / "walk_reward_haiku.reply.md"
    command = DEMO.format(stage="--stage walk", reward=reward) + f" --render {work}/grid.png"
    env = {**env, "MUJOCO_GL": "egl"}
    trees = {"before": old, "after": ROOT}
    for cwd in trees.values():
        run_once(command, cwd, env)
    samples = {key: [] for key in trees}
    for _ in range(ROUNDS):
        for key, cwd in trees.items():
            samples[key].append(run_once(command, cwd, env))
    return {key: summarise(value) for key, value in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="write the four-step report here")
    parser.add_argument("--markdown", action="store_true", help="print the notes and commands")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base = extract(BASELINE, Path(tmp) / "baseline")
        env = {**os.environ, "REWARD_CHECK_CACHE": str(Path(tmp) / "cache")}
        reward = base / "examples" / "walk_reward_swapped_legs.py"
        old_poses = base / "reward_check" / "keyframes" / "walk.yaml"
        before = DEMO.format(stage="--stage walk", reward=reward)
        after = DEMO.format(stage=f"--keyframes {old_poses}", reward=reward)
        now = DEMO.format(stage="--stage walk", reward=ROOT / "examples" / reward.name)
        current = checkout_copy(Path(tmp) / "current")
        installs = {(key, extra): footprint(source, extra, str(Path(tmp) / f"venv-{key}{extra}"))
                    for extra in ("", "[render]")
                    for key, source in (("before", base), ("after", current))}
        # pip's build leaves output in the source folders; take a clean baseline for the timings
        for leftover in (base / "build", *base.glob("*.egg-info")):
            shutil.rmtree(leftover, ignore_errors=True)
        for command, cwd in ((before, base), (after, ROOT), (now, ROOT)):
            run_once(command, cwd, env)  # compile bytecode and fill the cache
        samples = {"before": [], "after": [], "now": []}
        for _ in range(ROUNDS):
            for key, command, cwd in (("before", before, base), ("after", after, ROOT),
                                      ("now", now, ROOT)):
                samples[key] += [run_once(command, cwd, env) for _ in range(RUNS)]
        cold = {}
        for key, command in (("after", after), ("now", now)):
            runs = []
            for i in range(ROUNDS):
                empty = {**env, "REWARD_CHECK_CACHE": str(Path(tmp) / f"cold-{key}-{i}")}
                runs.append(run_once(command, ROOT, empty))
            cold[key] = summarise(runs)
        render = render_times(tmp, env)
    old, new, today = (summarise(samples[k]) for k in ("before", "after", "now"))

    def step(metric, unit, a, b, what):
        return {"metric": metric, "unit": unit, "before": a, "after": b, "what": what}

    report = {
        "speed": step("wall time, median", "s", round(old[0], 3), round(new[0], 3),
                      "Cached pose states, so a repeat run loads neither MuJoCo nor numpy; no "
                      "visual meshes or GL for scoring; fork instead of spawn for the sandbox"),
        "efficiency": step("CPU time of all processes, median", "s", round(old[1], 3),
                           round(new[1], 3), "Same changes: the poses are computed once"),
        "resources": step("peak resident memory of the largest process", "MiB",
                          round(old[2] / 1024, 2), round(new[2] / 1024, 2),
                          "A cached run holds only the interpreter, PyYAML and reward-check"),
        "size": step("installed footprint: site-packages of a fresh venv, base install",
                     "bytes", installs["before", ""][0], installs["after", ""][0],
                     "Depend on mujoco-core instead of the mujoco metapackage (no viewer or web "
                     "assets); GL packages moved to the [render] extra"),
    }
    report["render"] = step("wall time of score --render, 16 walk tiles, median", "s",
                            round(render["before"][0], 3), round(render["after"][0], 3),
                            "No shadow map or reflections; grey floor spots are drawn instead")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    if not args.markdown:
        print(json.dumps(report, indent=2))
        return
    shown = str(base)
    sizes = [(f"install footprint, {label}", installs["before", extra][0], installs["after", extra][0])
             for label, extra in (("base", ""), ("with `[render]`", "[render]"))]
    sizes.append(("files tracked by git", tracked_bytes(BASELINE), tracked_bytes()))
    size_rows = "\n".join(f"| {name} | {a:,} bytes | {b:,} bytes | {(b / a - 1) * 100:+.1f}% |"
                          for name, a, b in sizes)
    print(f"""## How these were measured

`python3 scripts/measure.py` reproduces them. Baseline: commit `{BASELINE}`, the last one before any
optimisation. Machine: {os.cpu_count()} vCPU cloud VM ({platform.machine()}, Linux {platform.release()}),
Python {platform.python_version()}. Timings are medians of {ROUNDS} rounds of {RUNS} runs, baseline and current
alternating; memory is the maximum seen. Timings on this shared VM vary between sessions, so compare
the two columns rather than the absolute values.

Commands (`BASE` is a `git archive {BASELINE}` extraction; the current code gets the baseline's seven
walk poses through `--keyframes`, so both score identical inputs):

```sh
# before, run in BASE
{before.replace(shown, "BASE")}
# after, run in this checkout
{after.replace(shown, "BASE")}
```

"After" is a repeat run, with the pose states cached. The first run, or any run after the keyframes
change, computes them again:

| command | cache | wall | CPU | peak memory |
|---|---|---|---|---|
| same seven poses | empty | {cold["after"][0]:.3f} s | {cold["after"][1]:.3f} s | {cold["after"][2] / 1024:.1f} MiB |
| same seven poses | filled | {new[0]:.3f} s | {new[1]:.3f} s | {new[2] / 1024:.1f} MiB |
| current sixteen walk poses | empty | {cold["now"][0]:.3f} s | {cold["now"][1]:.3f} s | {cold["now"][2] / 1024:.1f} MiB |
| current sixteen walk poses | filled | {today[0]:.3f} s | {today[1]:.3f} s | {today[2] / 1024:.1f} MiB |

## Rendering

Added later, so it has its own baseline: commit `{RENDER_BASELINE}`, which rendered with shadow maps.
Both sides run the same command on the same sixteen poses (it exits 1 because the reward has red
flags):

```sh
MUJOCO_GL=egl python3 -m reward_check score --stage walk --no-color \\
    examples/llm/walk_reward_haiku.reply.md --render /tmp/g.png
```

| `--render`, 16 walk tiles | before | after | change |
|---|---|---|---|
| wall time, median of {ROUNDS} | {render["before"][0]:.2f} s | {render["after"][0]:.2f} s | {(render["after"][0] / render["before"][0] - 1) * 100:+.0f}% |
| CPU time, median of {ROUNDS} | {render["before"][1]:.2f} s | {render["after"][1]:.2f} s | {(render["after"][1] / render["before"][1] - 1) * 100:+.0f}% |

The thumbnails lost their cast shadows; a grey spot under a foot now shows that it is on or near the
floor. Rendering here is software EGL, so a machine with a GPU will see different times.

## Disk space

| what is measured | before | after | change |
|---|---|---|---|
{size_rows}

Installed with `python -m venv --without-pip` then `pip --python <venv> install <source>[extra]`, summing
every file in `site-packages` (compiled bytecode included). The Go1 model (10 MB) is separate and
unchanged. Packages in the base install, before: {", ".join(installs["before", ""][1])}.
After: {", ".join(installs["after", ""][1])}. Versions are whatever pip resolved on the day.

"Tracked files" is the size of the repository's files; the current figure includes every pose, test
and feature added since the baseline. Running the tool also writes `__pycache__` in the checkout
and a few tens of kilobytes of cached states under `~/.cache/reward-check`.""")


if __name__ == "__main__":
    main()
