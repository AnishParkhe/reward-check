"""Labelled thumbnail grid of a stage's poses (needs MuJoCo offscreen GL and Pillow)."""
import ctypes.util
import math
import os
import sys
from collections import Counter

from .check import number
from .model import LEGS

WIDTH, HEIGHT = 240, 232  # one thumbnail
LABEL = 72
COLUMNS = 4
MIN_ARROW = 20  # pixels; a velocity pointing at the camera would draw as a stray arrowhead
RED, AMBER = (205, 25, 25), (235, 165, 0)
TRUNK_ARROW, FOOT_ARROW = (0, 140, 60), (200, 0, 160)


class RenderUnavailable(Exception):
    pass


def prepare_gl(render=True):
    """Choose MuJoCo's GL backend. Only has an effect before mujoco is first imported."""
    if not render:
        if "mujoco" not in sys.modules:
            os.environ["MUJOCO_GL"] = "disable"  # skips loading GLFW or EGL at all
    elif (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
          and ctypes.util.find_library("EGL")):
        os.environ.setdefault("MUJOCO_GL", "egl")


def _arrows(model, data, pose):
    """(start, vector, colour): trunk velocity, and each lifted front foot relative to the trunk."""
    import mujoco
    import numpy as np

    trunk_vel = data.qvel[0:3]
    speed = np.linalg.norm(trunk_vel)
    if speed > 0.05:
        length = min(0.22 + 0.3 * speed, 0.5)  # visible even when slow
        yield data.body("trunk").xpos.copy(), trunk_vel / speed * length, TRUNK_ARROW
    jacobian = np.zeros((3, model.nv))
    for leg in ("FR", "FL"):
        if not pose.state.foot_contact[leg]:
            mujoco.mj_jacSite(model, data, jacobian, None, model.site(leg).id)
            joints = slice(model.joint(f"{leg}_hip_joint").dofadr[0],
                           model.joint(f"{leg}_calf_joint").dofadr[0] + 1)
            relative = jacobian[:, joints] @ data.qvel[joints]  # the leg's own motion only
            if np.linalg.norm(relative) > 0.05:
                yield data.site(leg).xpos.copy(), relative, FOOT_ARROW


def project(model, camera, point):
    """Pixel position in a thumbnail of a world point seen by the free camera."""
    import numpy as np

    azimuth, elevation = np.radians([camera.azimuth, camera.elevation])
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                        np.sin(elevation)])
    right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
    offset = point - (camera.lookat - camera.distance * forward)
    focal = HEIGHT / 2 / np.tan(np.radians(model.vis.global_.fovy) / 2)
    depth = offset @ forward
    return (WIDTH / 2 + focal * (offset @ right) / depth,
            HEIGHT / 2 - focal * (offset @ np.cross(right, forward)) / depth)


def visible_arrows(model, camera, arrows):
    """(start, end, colour) in pixels for the arrows long enough on screen to read."""
    flat = [(project(model, camera, start), project(model, camera, start + vector), colour)
            for start, vector, colour in arrows]
    return [a for a in flat if math.dist(a[0], a[1]) >= MIN_ARROW]


def _floor_spots(Image, ImageChops, ImageDraw, model, data, camera, picture):
    """Grey spots under feet on or near the floor (and a head resting on it).

    They stand in for shadows, whose shadow map was most of the rendering time.
    """
    import numpy as np

    floor = picture.getpixel((2, HEIGHT - 3))
    spots = Image.new("RGB", picture.size, floor)
    draw = ImageDraw.Draw(spots)
    marks = [(data.site(leg).xpos, data.site(leg).xpos[2] - 0.023, 0.15) for leg in LEGS]
    marks.append((data.site("head").xpos, data.site("head").xpos[2], 0.02))
    for position, clearance, reach in marks:
        if clearance < reach:  # solid when touching, faint when just off the floor
            ground = np.array([position[0], position[1], 0.0])
            x, y = project(model, camera, ground)
            grey = (135, 142, 152) if clearance < 0.01 else (186, 192, 201)
            draw.ellipse([x - 9, y - 4.5, x + 9, y + 4.5], fill=grey)
    # only where the floor shows, so that a spot never covers the robot
    robot = ImageChops.difference(picture, Image.new("RGB", picture.size, floor))
    spots.paste(picture, mask=robot.convert("L").point(lambda v: 255 if v > 6 else 0))
    return spots


def _draw_arrow(draw, start, end, colour, scale):
    """A flat arrow with a white edge, drawn on top of the picture so nothing hides it."""
    (x0, y0), (x1, y1) = [(x * scale, y * scale) for x, y in (start, end)]
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    for grow, fill in ((1.5 * scale, (255, 255, 255)), (0, colour)):
        head, half = 11 * scale + 2 * grow, 5.5 * scale + grow
        bx, by = x1 - ux * 10 * scale, y1 - uy * 10 * scale  # base of the head
        draw.line([x0, y0, bx, by], fill=fill, width=int(3.5 * scale + 2 * grow))
        tip = (x1 + ux * grow * 1.5, y1 + uy * grow * 1.5)
        bx, by = tip[0] - ux * head, tip[1] - uy * head
        draw.polygon([tip, (bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half)],
                     fill=fill)


def _feet_down(state):
    down = [leg for leg, touching in state.foot_contact.items() if touching]
    return "all four" if len(down) == 4 else " ".join(down) or "none"


def _motion(state):
    """The velocities a picture cannot show, as a short line of text."""
    vx, pitching = state.base_lin_vel[0], state.base_ang_vel[1]
    parts = [f"vx {vx:+.1f} m/s"] if abs(vx) > 0.05 else []
    parts += [f"pitching {pitching:+.1f} rad/s"] if abs(pitching) > 0.05 else []
    if any(state.base_ang_vel[i] for i in (0, 2)):
        parts.append("shaking")
    return ", ".join(parts)


def borders(report):
    """Poses ranked too high (red) and the poses they beat or tie with (amber)."""
    red, amber = set(), set()
    for flag in (report or {}).get("flags", []):
        if flag["kind"] in ("order", "tie"):
            red.add(flag["poses"][0])
            amber.add(flag["poses"][1])
        elif flag["kind"] == "error":
            red.update(flag["poses"])
    return red, amber - red


def small_palette(Image, grid):
    """96 colours for the scenery plus exact arrow and border colours, which are too few
    pixels for automatic quantisation to keep."""
    exact = [TRUNK_ARROW, FOOT_ARROW, RED, AMBER, (255, 255, 255), (0, 0, 0)]
    base = grid.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    palette = Image.new("P", (1, 1))
    palette.putpalette(base.getpalette()[:96 * 3] + [c for colour in exact for c in colour])
    return grid.quantize(palette=palette, dither=Image.Dither.NONE)


def render_grid(model, stage, report, path):
    try:
        import mujoco
        import numpy as np
        from PIL import Image, ImageChops, ImageDraw, ImageFont
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    except Exception as e:  # missing Pillow, EGL or OpenGL: every platform fails differently
        hint = ("; install the extra: pip install -e '.[render]'"
                if isinstance(e, ImportError) else "")
        raise RenderUnavailable(f"{type(e).__name__}: {e}{hint}") from None

    rows = {r["pose"]: r for r in report["rows"]} if report else {}
    red, amber = borders(report)
    columns = min(COLUMNS, len(stage.poses))
    height = (HEIGHT + LABEL) * math.ceil(len(stage.poses) / columns)
    grid = Image.new("RGB", (WIDTH * columns, height + 40), "white")
    draw = ImageDraw.Draw(grid)
    big, small = ImageFont.load_default(14), ImageFont.load_default(12)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = 0, 0, 0.43
    # front three-quarter view from above: both front feet show and the horizon is out of frame
    camera.distance, camera.azimuth, camera.elevation = 1.75, 55, -28

    usual = Counter(_feet_down(p.state) for p in stage.poses).most_common(1)[0][0]
    for i, pose in enumerate(stage.poses):
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = pose.qpos, pose.qvel
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        picture = _floor_spots(Image, ImageChops, ImageDraw, model, data, camera,
                               Image.fromarray(renderer.render()))
        arrows = visible_arrows(model, camera, _arrows(model, data, pose))
        if arrows:  # drawn at 3x and scaled down, which smooths the edges
            large = picture.resize((3 * WIDTH, 3 * HEIGHT), Image.Resampling.BICUBIC)
            overlay = ImageDraw.Draw(large)
            for start, end, colour in arrows:
                _draw_arrow(overlay, start, end, colour, 3)
            picture = large.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        x, y = WIDTH * (i % columns), (HEIGHT + LABEL) * (i // columns)
        grid.paste(picture, (x, y))
        draw.text((x + 8, y + HEIGHT + 2), pose.name, fill="black", font=big)
        line = pose.role
        if pose.name in rows:
            total = rows[pose.name]["total"]
            line = ("no score" if total is None else f"score {number(total)}") + f"  ({line})"
        draw.text((x + 8, y + HEIGHT + 20), line, fill=(60, 60, 60), font=small)
        notes = [(_motion(pose.state), TRUNK_ARROW)]
        if _feet_down(pose.state) != usual:  # say which feet are down where that sets it apart
            notes.insert(0, (f"feet down: {_feet_down(pose.state)}", "black"))
        for row, (text, fill) in enumerate(n for n in notes if n[0]):
            draw.text((x + 8, y + HEIGHT + 36 + 16 * row), text, fill=fill, font=small)
        colour = RED if pose.name in red else AMBER if pose.name in amber else None
        if colour:
            draw.rectangle([x + 1, y + 1, x + WIDTH - 2, y + HEIGHT + LABEL - 2],
                           outline=colour, width=4)
    renderer.close()
    draw.text((8, height + 4), "Arrows: green = trunk velocity, pink = lifted foot relative to "
              "the trunk. Grey spot: foot on (dark) or near the floor.", fill="black", font=small)
    if report:
        draw.text((8, height + 21), "Border: red = ranked too high; amber = a pose it beats or "
                  "ties with.", fill="black", font=small)
    if str(path).lower().endswith(".png"):
        small_palette(Image, grid).save(path, optimize=True)
    else:
        grid.save(path, quality=90)
