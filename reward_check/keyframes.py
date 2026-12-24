"""Keyframe files: reading, validating, and caching the states computed from them.

Nothing here imports numpy or MuJoCo at module level. Once a stage's states are
cached, scoring a reward needs neither.
"""
import dataclasses
import hashlib
import json
import math
import os
import re
from importlib import resources
from pathlib import Path

from . import __version__
from .model import LEGS, find_model_dir
from .state import State

STAGES = ("tip_up", "hold", "walk")
JOINTS = ("hip", "thigh", "calf")
JOINT_NAMES = {f"{leg}_{part}_joint" for leg in LEGS for part in JOINTS}


@dataclasses.dataclass
class Pose:
    name: str
    role: str
    description: str
    state: State
    problems: list  # joint range and floor penetration violations
    qpos: object = None  # numpy arrays, only when computed here (needed for rendering)
    qvel: object = None


@dataclasses.dataclass
class Stage:
    name: str
    description: str
    poses: list
    expect: list  # (higher pose, lower pose)
    best: list    # the top-scoring pose must be one of these


def _need(ok, where, what):
    if not ok:
        raise ValueError(f"keyframes: {where} {what}")


def _keys(value, where, required, optional=()):
    _need(isinstance(value, dict), where, "must be a mapping")
    missing = [k for k in required if k not in value]
    _need(not missing, where, f"is missing {', '.join(missing)}")
    unknown = [str(k) for k in value if k not in (*required, *optional)]
    _need(not unknown, where, f"has unknown keys: {', '.join(unknown)}")


def _number(value, where):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        finite = False
    _need(finite, where, "must be a finite number")


def _triple(value, where):
    _need(isinstance(value, list) and len(value) == 3, where, "must be a list of 3 numbers")
    for item in value:
        _number(item, where)


def validate_spec(spec):
    """Raise ValueError with a readable message unless `spec` is a well-formed stage."""
    _keys(spec, "the file", ("stage", "description", "poses", "expect", "best"))
    _need(isinstance(spec["stage"], str) and re.fullmatch(r"[\w-]+", spec["stage"]),
          "`stage`", "must be a name made of letters, digits, _ or -")
    _need(isinstance(spec["description"], str), "`description`", "must be text")
    _need(isinstance(spec["poses"], list) and len(spec["poses"]) >= 2, "`poses`",
          "must list at least two poses")
    names = []
    for i, pose in enumerate(spec["poses"], 1):
        _keys(pose, f"pose {i}", ("name", "role", "legs"),
              ("description", "pitch_deg", "roll_deg", "plant", "airborne", "vel"))
        name = pose["name"]
        _need(isinstance(name, str) and re.fullmatch(r"[\w-]+", name), f"pose {i} `name`",
              "must be a name made of letters, digits, _ or -")
        where = f"pose {name}"
        _need(name not in names, where, "appears twice")
        names.append(name)
        _need(pose["role"] in ("good", "bad"), where, "`role` must be good or bad")
        _need(isinstance(pose.get("description", ""), str), where, "`description` must be text")
        for key in ("pitch_deg", "roll_deg", "airborne"):
            _number(pose.get(key, 0), f"{where} `{key}`")
        _need(pose.get("airborne", 0) >= 0, where, "`airborne` cannot be negative")
        _keys(pose["legs"], f"{where} `legs`", LEGS)
        for leg in LEGS:
            _triple(pose["legs"][leg], f"{where} leg {leg}")
        plant = pose.get("plant", [])
        _need(isinstance(plant, list) and all(p in LEGS for p in plant), where,
              f"`plant` must be a list drawn from {', '.join(LEGS)}")
        vel = pose.get("vel", {})
        _keys(vel, f"{where} `vel`", (), ("lin", "ang", "joints"))
        for key in ("lin", "ang"):
            _triple(vel.get(key, [0, 0, 0]), f"{where} `vel.{key}`")
        joints = vel.get("joints", {})
        _keys(joints, f"{where} `vel.joints`", (), JOINT_NAMES)
        for value in joints.values():
            _number(value, f"{where} `vel.joints`")
    _need(isinstance(spec["expect"], list), "`expect`", "must be a list")
    for item in spec["expect"]:
        _need(isinstance(item, list) and len(item) == 3 and item[1] in (">", "<")
              and item[0] in names and item[2] in names and item[0] != item[2],
              "`expect`", f"entry {item!r} must be [pose, '>' or '<', other pose]")
    _need(isinstance(spec["best"], list) and spec["best"]
          and all(b in names for b in spec["best"]), "`best`", "must be a list of pose names")


def read_spec(source):
    """`source` is a built-in stage name or the path of a keyframe file. Returns (spec, bytes)."""
    import yaml

    if source in STAGES:
        raw = resources.files("reward_check").joinpath("keyframes", f"{source}.yaml").read_bytes()
    else:
        raw = Path(source).read_bytes()
    try:
        spec = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ValueError(f"keyframes: {source} is not valid YAML: {e}") from None
    validate_spec(spec)
    return spec, raw


def make_stage(spec, poses):
    return Stage(spec["stage"], spec["description"], poses,
                 [(a, b) if op == ">" else (b, a) for a, op, b in spec["expect"]], spec["best"])


def cache_root():
    return Path(os.environ.get("REWARD_CHECK_CACHE") or Path.home() / ".cache" / "reward-check")


def _cache_file(raw, model_dir):
    """Keyed on the keyframes, the model, the package version and the code computing states."""
    digest = hashlib.sha256()
    code = [Path(__file__).with_name(n) for n in ("model.py", "state.py", "poses.py")]
    for part in (raw, (model_dir / "go1.xml").read_bytes(), __version__.encode(),
                 *(f.read_bytes() for f in code)):
        digest.update(hashlib.sha256(part).digest())
    return cache_root() / "states" / f"{digest.hexdigest()[:32]}.json"


def _from_cache(path):
    try:
        poses = []
        for p in json.loads(path.read_text()):
            state = p.pop("state")
            for key in ("base_lin_vel", "base_ang_vel"):
                state[key] = tuple(state[key])
            poses.append(Pose(state=State(**state), **p))
        return poses
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None  # missing or damaged: compute again


def _to_cache(path, poses):
    rows = [{"name": p.name, "role": p.role, "description": p.description,
             "state": vars(p.state), "problems": p.problems} for p in poses]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(rows))
        os.replace(temporary, path)
    except OSError:
        pass  # a read-only home only costs speed


def load(source, model_dir=None, render=False):
    """(Stage, model). The model is None when the states came from the cache."""
    spec, raw = read_spec(source)
    cache = _cache_file(raw, find_model_dir(model_dir))
    if not render:
        poses = _from_cache(cache)
        if poses:
            return make_stage(spec, poses), None
    from .render import prepare_gl
    prepare_gl(render)  # before mujoco is imported
    from .model import load_model
    from .poses import build_stage
    model = load_model(model_dir, visuals=render)
    stage = build_stage(model, spec)
    _to_cache(cache, stage.poses)
    return stage, model
