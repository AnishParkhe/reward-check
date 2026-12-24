"""The post's demo video (1080x1080, 25 fps): real MuJoCo footage of the shipped policies.

    python scripts/media/make_video.py <out_dir>/demo.mp4 <out_dir>/check_local_tip_up.png <out_dir>/hero_handstand.jpg

Needs the [train,render] extras, matplotlib and ffmpeg on PATH; uses the Inter font if installed.
Run make_media.py first. <check_grid.png> is an image of the check output; the one used is
committed as docs/check_local_tip_up.png (the flags of
`reward-check score --stage tip_up trained/tip_up_local_qwen7b/reward.py`, today's poses).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

from reward_check.train import Actor, make_env_class  # noqa: E402

W = H = 1080
FPS = 25
BOLD = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
REG = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
INK, SUB, BG = (25, 25, 25), (102, 102, 102), (238, 240, 245)
CAPTION_H = 190


def f(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:          # no Inter: fall back to DejaVu, then Pillow's default
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if path == BOLD else "DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size)


def policy_frames(name, seconds, size, distance=1.8, azimuth=120, elevation=-18, seed=100):
    """seconds of the seed-100 episode at 25 fps (every other 50 Hz step), rendered at size."""
    folder = REPO / "trained" / name
    run = json.loads((folder / "run.json").read_text())
    env = make_env_class()((folder / "reward.py").read_text(), run["stage"], visuals=True,
                           end_on_leg_contact=bool(run.get("end_on_leg_contact")))
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = max(size), max(size)
    r = mujoco.Renderer(env.model, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
    actor = Actor(folder)
    obs, _ = env.reset(seed=seed)
    frames = []
    for step in range(int(seconds * FPS) * 2):
        if step % 2 == 0:
            cam.lookat[:] = env.data.xpos[env.trunk]
            r.update_scene(env.data, cam)
            frames.append(r.render().copy())
        obs, *_ = env.step(actor.act(obs))
    r.close()
    return frames


def caption(img, text, sub=None):
    """White band at the bottom with one short line (and an optional grey line)."""
    d = ImageDraw.Draw(img)
    d.rectangle((0, H - CAPTION_H, W, H), fill=(255, 255, 255))
    ft = f(BOLD, 50)
    y = H - CAPTION_H + (40 if sub else 68)
    d.text((W // 2, y), text, font=ft, fill=INK, anchor="mt")
    if sub:
        d.text((W // 2, y + 72), sub, font=f(REG, 32), fill=SUB, anchor="mt")
    return img


def tag(img, text, xy):
    d = ImageDraw.Draw(img)
    ft = f(BOLD, 30)
    b = d.textbbox(xy, text, font=ft, anchor="lt")
    d.rounded_rectangle((b[0] - 12, b[1] - 10, b[2] + 12, b[3] + 10), radius=10, fill=(255, 255, 255))
    d.text(xy, text, font=ft, fill=INK, anchor="lt")


def still(img, n, text, sub=None):
    return [caption(img.copy(), text, sub) for _ in range(n)]


def title_scene(hero):
    bg = Image.open(hero).convert("RGB")
    bg = bg.crop(((bg.width - bg.height) // 2, 0, (bg.width + bg.height) // 2, bg.height)).resize((W, H))
    out = []
    n = int(3.5 * FPS)
    for i in range(n):
        frame = bg.copy()
        frame = caption(frame, "I asked a local LLM for a reward.", "Then I trained a robot dog on it.")
        out.append(frame)
    return out


def code_scene():
    code = (REPO / "trained" / "tip_up_local_qwen7b" / "reward.py").read_text().splitlines()
    keep = [ln for ln in code if ln.strip() and not ln.strip().startswith("#")][:14]
    img = Image.new("RGB", (W, H), (28, 30, 38))
    d = ImageDraw.Draw(img)
    d.text((60, 50), "tip_up reward, written by Qwen2.5-Coder 7B on a CPU", font=f(REG, 30), fill=(170, 176, 190))
    y = 120
    for ln in keep:
        hot = "level" in ln or "trunk_pitch_penalty =" in ln
        if hot:
            d.rectangle((40, y - 6, W - 40, y + 40), fill=(90, 50, 30))
        d.text((60, y), ln[:58], font=f(MONO, 26), fill=(255, 214, 170) if hot else (225, 228, 235))
        y += 50
    return still(img, int(5 * FPS), "It pays for staying level.", "Copied from my prompt's example.")


def check_scene(grid):
    g = Image.open(grid).convert("RGB")
    g = g.crop((0, 0, 960, 900))
    g.thumbnail((W - 80, H - CAPTION_H - 60))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    img.paste(g, ((W - g.width) // 2, 30))
    return still(img, int(5 * FPS), "The check flagged it first.", "Today's poses: the last came after training.")


def side_by_side(seconds):
    size = (536, H - CAPTION_H)
    a = policy_frames("tip_up_hand_written", seconds, size)
    b = policy_frames("tip_up_local_qwen7b", seconds, size)
    out = []
    for fa, fb in zip(a, b):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        img.paste(Image.fromarray(fa), (0, 0))
        img.paste(Image.fromarray(fb), (544, 0))
        tag(img, "my reward: passes", (24, 24))
        tag(img, "LLM reward: flagged", (568, 24))
        out.append(caption(img, "Trained anyway. Right about this one.", "Left tips up. Right never does."))
    return out


def single(name, seconds, text, sub, distance=1.7):
    frames = policy_frames(name, seconds, (W, H - CAPTION_H), distance=distance)
    out = []
    for fr in frames:
        img = Image.new("RGB", (W, H), (255, 255, 255))
        img.paste(Image.fromarray(fr), (0, 0))
        out.append(caption(img, text, sub))
    return out


def path_scene():
    img = Image.new("RGB", (W, H), (255, 255, 255))
    plot = Image.open(Path(sys.argv[2]).with_name("warm_start_path.png")).convert("RGB")
    plot.thumbnail((W - 80, H - CAPTION_H - 40))
    img.paste(plot, ((W - plot.width) // 2, 20))
    return still(img, int(3.5 * FPS), "Two full circles. Ends 7 cm away.", "The reward paid for speed, not distance.")


def end_scene():
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W // 2, 330), "reward-check", font=f(BOLD, 84), fill=INK, anchor="mt")
    d.text((W // 2, 450), "check the reward, then train it", font=f(REG, 40), fill=SUB, anchor="mt")
    d.text((W // 2, 560), "github.com/AnishParkhe/reward-check", font=f(BOLD, 38), fill=(37, 125, 224), anchor="mt")
    return still(img, int(3.5 * FPS), "Code, policies and videos in the repo.")


def main():
    out, grid, hero = sys.argv[1:4]
    frames = []
    frames += title_scene(hero)
    frames += code_scene()
    frames += check_scene(grid)
    frames += side_by_side(9)
    frames += single("hold_hand_written", 6, "Hold, my reward: 8 s every replay.", "It turns while it holds.")
    frames += single("walk_warm_start", 6, "Walk, my reward: it found a loophole.", "Its front feet slide in circles.")
    frames += path_scene()
    frames += end_scene()
    hold = [frames[-1]] * FPS                                    # 1 s still ending
    fade = [Image.blend(frames[-1], Image.new("RGB", (W, H), (255, 255, 255)), (i + 1) / 10) for i in range(10)]
    allf = frames + hold + fade
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for fr in allf:
        ff.stdin.write(np.asarray(fr.convert("RGB"), dtype=np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out, len(frames) / FPS, "s content +", (len(hold) + len(fade)) / FPS, "s hold/fade")


if __name__ == "__main__":
    main()
