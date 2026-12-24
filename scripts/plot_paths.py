"""Top-down paths of trained policies: where the trunk went in the first evaluation episode.

    python scripts/plot_paths.py --out docs/paths.png

Plays each run in trained/ like `reward-check play` (seed 100, no exploration noise) and draws the
trunk's path seen from above, all panels at the same scale. Needs the [train] extra and matplotlib.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reward_check.train import EPISODE_STEPS, Actor, make_env_class  # noqa: E402

RUNS = [("tip_up_hand_written", "tip_up, hand-written"),
        ("hold_hand_written", "hold"),
        ("walk_first_try", "walk, first try"),
        ("walk_warm_start", "walk, warm start")]


def trace(out, seed=100):
    run = json.loads((out / "run.json").read_text())
    env = make_env_class()((out / "reward.py").read_text(), run["stage"], None,
                           end_on_leg_contact=bool(run.get("end_on_leg_contact", False)))
    actor = Actor(out)
    obs, _ = env.reset(seed=seed)
    xy = [env.data.xpos[env.trunk][:2].copy()]
    for _ in range(EPISODE_STEPS):
        obs, _, fell, _, _ = env.step(actor.act(obs))
        xy.append(env.data.xpos[env.trunk][:2].copy())
        if fell:
            break
    env.close()
    xy = np.array(xy)
    return xy - xy[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/paths.png")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 12,
                         "axes.edgecolor": "#c9ccd1", "axes.labelcolor": "#4a4f57",
                         "xtick.color": "#6b7079", "ytick.color": "#6b7079"})
    paths = [(label, trace(ROOT / "trained" / name)) for name, label in RUNS]
    lim = max(np.abs(p).max() for _, p in paths) * 1.15
    fig, axes = plt.subplots(1, len(paths), figsize=(4 * len(paths), 4.6), dpi=150)
    for ax, (label, p) in zip(axes, paths):
        length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
        net = float(np.hypot(*p[-1]))
        ax.plot(p[:, 0], p[:, 1], color="#257de0", lw=2, solid_capstyle="round")
        ax.scatter([0], [0], s=70, color="white", edgecolor="#1d2026", lw=1.6, zorder=3)
        ax.scatter([p[-1, 0]], [p[-1, 1]], s=70, color="#1d2026", zorder=3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(color="#eceef1", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left", fontsize=13, fontweight="semibold", color="#1d2026")
        ax.text(0.03, 0.03, f"path {length:.1f} m · ends {net:.2f} m from start",
                transform=ax.transAxes, fontsize=10.5, color="#4a4f57")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.suptitle("Where the trunk went in 8 s, seen from above (○ start, ● end)",
                 x=0.01, ha="left", fontsize=14, color="#1d2026")
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print(args.out)


if __name__ == "__main__":
    main()
