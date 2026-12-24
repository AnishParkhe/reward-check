"""Stills for the reward-check article, rendered from the shipped policies (seed 100 episodes).

    python scripts/media/make_media.py <out_dir>    # hero, filmstrip, triptych, walk chart, warm-start path

Needs the [train,render] extras and matplotlib; uses the Inter font if installed, else DejaVu Sans.
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from reward_check.state import state_from_data  # noqa: E402
from reward_check.train import Actor, CONTROL_DT, make_env_class  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_REG = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
INK, SUB = (25, 25, 25), (102, 102, 102)


def font(size, bold=True):
    try:
        return ImageFont.truetype(FONT if bold else FONT_REG, size)
    except OSError:              # no Inter: fall back to DejaVu, then Pillow's default
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size)


def episode_frames(name, times, size=(960, 720), azimuth=120, distance=1.8, elevation=-18, seed=100):
    """Frames of trained/<name> at the given times (s) of its seed-100 episode, plus each State."""
    folder = REPO / "trained" / name
    run = json.loads((folder / "run.json").read_text())
    env = make_env_class()((folder / "reward.py").read_text(), run["stage"], visuals=True,
                           end_on_leg_contact=bool(run.get("end_on_leg_contact")))
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = size
    renderer = mujoco.Renderer(env.model, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
    actor = Actor(folder)
    obs, _ = env.reset(seed=seed)
    wanted = {round(t / CONTROL_DT) for t in times}
    shots = {}
    if 0 in wanted:
        cam.lookat[:] = env.data.xpos[env.trunk]
        renderer.update_scene(env.data, cam)
        shots[0] = (renderer.render().copy(), state_from_data(env.model, env.data))
    for step in range(1, max(wanted) + 1):
        obs, *_ = env.step(actor.act(obs))
        if step in wanted:
            cam.lookat[:] = env.data.xpos[env.trunk]
            renderer.update_scene(env.data, cam)
            shots[step] = (renderer.render().copy(), state_from_data(env.model, env.data))
    renderer.close()
    return [shots[round(t / CONTROL_DT)] for t in times]


def label(img, text, sub=None, pad=18, size=30):
    """A white rounded card in the top-left corner with a title and an optional grey line."""
    d = ImageDraw.Draw(img)
    f, fs = font(size), font(int(size * 0.72), bold=False)
    x, y = pad + 4, pad + 4
    tb = d.textbbox((x, y), text, font=f, anchor="lt")
    right, bottom = tb[2], tb[3]
    if sub:
        sb = d.textbbox((x, bottom + 10), sub, font=fs, anchor="lt")
        right, bottom = max(right, sb[2]), sb[3]
    d.rounded_rectangle((pad - 8, pad - 6, right + 12, bottom + 10), radius=10, fill=(255, 255, 255))
    d.text((x, y), text, font=f, fill=INK, anchor="lt")
    if sub:
        d.text((x, tb[3] + 10), sub, font=fs, fill=SUB, anchor="lt")
    return img


def hero():
    (img, s), = episode_frames("hold_hand_written", [4.0], size=(1920, 1080), azimuth=105, distance=1.45,
                               elevation=-12)
    Image.fromarray(img).save(OUT / "hero_handstand.jpg", quality=90)
    return s


def filmstrip():
    times = [0.0, 0.06, 0.12, 0.3, 1.0, 4.0]
    shots = episode_frames("tip_up_hand_written", times, size=(480, 600), distance=1.6)
    tiles = []
    for (img, s), t in zip(shots, times):
        tile = Image.fromarray(img)
        label(tile, f"{t:.2f} s", f"pitch {math.degrees(s.trunk_pitch):.0f}°", size=26)
        tiles.append(tile)
    strip = Image.new("RGB", (480 * 6 + 10 * 5, 600), (255, 255, 255))
    for i, tile in enumerate(tiles):
        strip.paste(tile, (i * 490, 0))
    strip.save(OUT / "tip_up_filmstrip.jpg", quality=90)


def triptych():
    names = [("hold_hand_written", "hold", "handstand for 8 s, turning"),
             ("walk_first_try", "walk, first try", "tips up, then folds over"),
             ("walk_warm_start", "walk, warm start", "front feet slide in circles")]
    tiles = []
    for name, title, sub in names:
        (img, _), = episode_frames(name, [6.0], size=(640, 720), distance=1.7)
        tiles.append(label(Image.fromarray(img), title, sub, size=28))
    out = Image.new("RGB", (640 * 3 + 20, 720), (255, 255, 255))
    for i, tile in enumerate(tiles):
        out.paste(tile, (i * 650, 0))
    out.save(OUT / "hold_and_walk.jpg", quality=90)


def chart():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    for f in (FONT, FONT_REG):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": "#cccccc",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
    runs = [("walk_first_try", "first try", "#257de0"), ("walk_warm_start", "warm start from hold", "#f47230")]
    for name, text, colour in runs:
        rows = [json.loads(line) for line in (REPO / "trained" / name / "history.jsonl").read_text().splitlines()]
        x = np.array([r["steps"] for r in rows]) / 1e6
        y = np.array([r["mean_return"] / r["mean_length"] for r in rows])
        ax.plot(x, y, color=colour, linewidth=2, solid_capstyle="round")
        ax.annotate(text, (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    color="#191919", fontsize=14)
    for value, text in ((9.1, "a forward step scores 9.1"), (7.5, "a planted handstand scores 7.5")):
        ax.axhline(value, color="#999999", linewidth=1.2, linestyle=(0, (4, 4)))
        below = value < 8   # the warm-start curve runs just above 7.5, so that label goes underneath
        ax.annotate(text, (0.02, value), xytext=(0, -20 if below else 6), textcoords="offset points", color="#666666", fontsize=13)
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("reward per step")
    ax.set_xlim(0, 3.55)
    ax.set_ylim(0, 10.2)
    ax.grid(axis="y", color="#eeeeee")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("Walk: neither run reaches what a forward step scores", x=0.075, ha="left",
                 fontsize=19, fontweight="semibold", color="#191919")
    ax.set_title("Same reward, PPO, 3M steps each. Mean reward per step over the last 20 episodes.",
                 loc="left", fontsize=13, color="#666666", pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "walk_training.png")


def path():
    """The warm-start walk's trunk path seen from above, square, for the video."""
    sys.path.insert(0, str(REPO / "scripts"))
    from plot_paths import trace
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):  # absent: DejaVu
        font_manager.fontManager.addfont(str(fp))
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 20, "axes.edgecolor": "#c9ccd1",
                         "xtick.color": "#6b7079", "ytick.color": "#6b7079", "axes.labelcolor": "#4a4f57"})
    p = trace(REPO / "trained" / "walk_warm_start")
    fig, ax = plt.subplots(figsize=(8, 7.6), dpi=125)
    ax.plot(p[:, 0], p[:, 1], color="#257de0", lw=4, solid_capstyle="round")
    ax.scatter([0], [0], s=260, color="white", edgecolor="#1d2026", lw=3, zorder=3, label="start")
    ax.scatter([p[-1, 0]], [p[-1, 1]], s=200, color="#1d2026", zorder=4, label="end, after 8 s")
    ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.6, 0.9); ax.set_aspect("equal")
    ax.grid(color="#eceef1", lw=1); ax.set_axisbelow(True)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("walk, warm start: the trunk seen from above", loc="left", fontsize=22, color="#1d2026")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "warm_start_path.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    only = set(sys.argv[2:]) or {"hero", "filmstrip", "triptych", "chart", "path"}
    for name in ("hero", "filmstrip", "triptych", "chart", "path"):
        if name in only:
            globals()[name]()
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)
