"""Locate, fetch and load the MuJoCo Menagerie Unitree Go1 model (not vendored)."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
LEGS = ("FR", "FL", "RR", "RL")


def cache_dir():
    return Path.home() / ".cache" / "reward-check" / "unitree_go1"


def find_model_dir(model_dir=None):
    """--model-dir flag, else $REWARD_CHECK_GO1, else the cache directory."""
    chosen = model_dir or os.environ.get("REWARD_CHECK_GO1")
    path = Path(chosen).expanduser() if chosen else cache_dir()
    if not (path / "go1.xml").is_file():
        raise FileNotFoundError(f"no go1.xml in {path}. Run `reward-check fetch-model`, "
                                "or pass --model-dir / set REWARD_CHECK_GO1.")
    return path


def fetch_model(dest=None):
    """Sparse-clone unitree_go1 at the pinned commit; keep the XML, its meshes and the licence."""
    dest = Path(dest) if dest else cache_dir()
    if (dest / "go1.xml").is_file():
        return dest
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args):
            subprocess.run(["git", "-C", tmp, *args], check=True)
        git("init", "--quiet")
        git("remote", "add", "origin", MENAGERIE_URL)
        git("sparse-checkout", "set", "unitree_go1")
        git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", MENAGERIE_COMMIT)
        git("checkout", "--quiet", "FETCH_HEAD")
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = Path(tmp) / "unitree_go1"
        (dest / "assets").mkdir(parents=True, exist_ok=True)
        for mesh in (source / "assets").glob("*.stl"):
            shutil.copy(mesh, dest / "assets")
        for name in ("LICENSE", "go1.xml"):  # go1.xml last: its presence means "complete"
            shutil.copy(source / name, dest)
    return dest


def _collision_only_xml(path):
    """go1.xml without its visual meshes. Inertias are given explicitly, so physics is unchanged."""
    root = ElementTree.parse(path).getroot()
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and child.get("class") == "visual"):
                parent.remove(child)
    return ElementTree.tostring(root, encoding="unicode")


def _add_scenery(mujoco, spec):
    """Sky and lights, needed only for rendering."""
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0.93, 0.94, 0.96], rgb2=[0.93, 0.94, 0.96], width=64, height=384)
    # a directional light: an even floor reads better and compresses far better than a spotlight
    return spec.worldbody.add_light(pos=[0.5, -1, 2], dir=[-0.2, 0.5, -0.9],
                                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)


def _add_video_scenery(mujoco, spec, light, floor):
    """For clips of moving policies only (not the pose thumbnails, whose contact spots need a plain
    floor): a checkered floor so turning and drift show, and a light that follows the robot so its
    shadow stays sharp and with it."""
    light.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    spec.add_texture(name="floor_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.80, 0.81, 0.84],
                     rgb2=[0.70, 0.72, 0.76], width=300, height=300)
    material = spec.add_material(name="floor_grid")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"
    material.texrepeat, material.texuniform = [4, 4], True
    floor.material, floor.rgba = "floor_grid", [1, 1, 1, 1]


def load_model(model_dir=None, visuals=True, video=False):
    """Go1 plus a floor. Front legs are tinted so renders show which end is which.

    visuals=False leaves out the meshes and scenery: same physics, much faster to load.
    """
    path = find_model_dir(model_dir) / "go1.xml"
    try:
        model = _compile(path, visuals, video)
        # everything the poses and the State rely on; each lookup raises KeyError if absent
        model.key("home"), model.body("trunk"), model.site("head")
        for leg in LEGS:
            model.geom(leg), model.site(leg)
            for part in ("hip", "thigh", "calf"):
                model.joint(f"{leg}_{part}_joint")
    except (ElementTree.ParseError, ValueError, KeyError) as e:
        reason = str(e).strip("'\"").splitlines()[0][:200]
        raise ValueError(f"{path} is not the Menagerie Go1 model ({reason}). "
                         "`reward-check fetch-model` downloads the right one.") from None
    return model


def _compile(path, visuals, video=False):
    import mujoco

    light = None
    if visuals:
        spec = mujoco.MjSpec.from_file(str(path))
        light = _add_scenery(mujoco, spec)
    else:
        spec = mujoco.MjSpec.from_string(_collision_only_xml(path))
    floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                    size=[0, 0, 0.05], rgba=[0.72, 0.74, 0.77, 1])
    if visuals and video:
        _add_video_scenery(mujoco, spec, light, floor)
    model = spec.compile()
    if visuals and video:
        model.vis.quality.shadowsize = 8192   # the default leaves speckles on the checkered floor
    for g in range(model.ngeom):
        if model.geom_group[g] == 2:  # visual meshes
            body = model.body(model.geom_bodyid[g]).name
            model.geom_matid[g] = -1
            model.geom_rgba[g] = ([0.95, 0.5, 0.1, 1] if body[:2] in ("FR", "FL") else
                                  [0.2, 0.4, 0.75, 1] if body[:2] in ("RR", "RL") else
                                  [0.35, 0.36, 0.4, 1])
    return model
