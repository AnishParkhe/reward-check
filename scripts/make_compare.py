"""Side-by-side clips of trained policies. The two in docs/ were made with:

    python scripts/make_compare.py \
        trained/tip_up_hand_written "tip_up: hand-written reward (passes)" \
        trained/tip_up_local_qwen7b "tip_up: local Qwen2.5-Coder 7B reward (fails)" --out docs/tip_up_compare
    python scripts/make_compare.py trained/hold_hand_written "hold" \
        trained/walk_first_try "walk, first try" \
        trained/walk_warm_start "walk, warm start from hold" --out docs/hold_walk

Each policy plays its first evaluation episode (seed 100, no exploration noise), filmed every other
step at 25 fps by a camera that follows the robot's position but not its heading, over a
checkered floor, so turning and drift show. The clip ends at
the last frame of its final quarter where the FIRST policy has only its front feet down and the
trunk pitched 40 degrees or more (so the hold frame shows the behaviour, not a mid-rock moment),
then holds that frame for 1 s. Writes <out>.mp4 (H.264) and <out>.webp (animated, smaller).
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward_check.render import prepare_gl  # noqa: E402

prepare_gl()

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from reward_check.train import play, write_video  # noqa: E402


def label(frame, text):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    box = draw.textbbox((12, 10), text, font=font)
    draw.rectangle((box[0] - 6, box[1] - 5, box[2] + 6, box[3] + 5), fill=(255, 255, 255))
    draw.text((12, 10), text, fill=(34, 34, 34), font=font)
    return np.asarray(image)


def end_index(states):
    """Last frame in the final quarter showing the first policy's behaviour; else the last frame."""
    good = [i for i, s in enumerate(states) if i >= 0.75 * len(states)
            and (s.foot_contact["FR"] or s.foot_contact["FL"])
            and not (s.foot_contact["RR"] or s.foot_contact["RL"]) and math.degrees(s.trunk_pitch) >= 40]
    return (good[-1] if good else len(states) - 1) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pairs", nargs="+", help="folder label folder label ...")
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--model-dir")
    args = ap.parse_args()
    if len(args.pairs) % 2:
        ap.error("give a label after each folder")
    clips = []
    for folder, text in zip(args.pairs[::2], args.pairs[1::2]):
        _, _, frames = play(folder, video=None, episodes=1, model_dir=args.model_dir, record=True)
        clips.append((frames, text))
    stop = end_index([s for _, s in clips[0][0]])
    length = min(stop, *(len(f) for f, _ in clips))
    joined = [np.hstack([label(f[i][0], text) for f, text in clips]) for i in range(length)]
    write_video(joined, f"{args.out}.mp4")
    scale = min(0.75, 900 / joined[0].shape[1])   # README-sized: at most 900 px wide
    size = (round(joined[0].shape[1] * scale), round(joined[0].shape[0] * scale))
    images = [Image.fromarray(f).resize(size, Image.LANCZOS) for f in joined[::2]]
    images += [images[-1]] * 12    # 1 s hold at 12.5 fps
    images[0].save(f"{args.out}.webp", save_all=True, append_images=images[1:], duration=80, loop=0,
                   quality=55, method=6)
    print(f"wrote {args.out}.mp4 and {args.out}.webp ({length} frames, ends at {length / 25:.2f} s)")


if __name__ == "__main__":
    main()
