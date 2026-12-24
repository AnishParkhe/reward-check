"""The read-only State a reward function sees, built from a MuJoCo qpos/qvel.

Conventions: world z is up, the robot's nose points along its +x axis.
trunk_pitch is positive when the nose is DOWN; trunk_roll is positive when the
right side is DOWN. Pitch keeps counting past vertical (90 deg = 1.571 rad).
"""
import math
from dataclasses import dataclass
from types import MappingProxyType

from .model import LEGS

FOOT_RADIUS = 0.023
CONTACT_HEIGHT = 0.01

# name -> (type and unit, meaning). Used for the LLM prompt and the README.
FIELDS = {
    "trunk_pitch": ("float, rad", "0 = level, positive = nose DOWN; 1.571 = nose straight down, "
                    "larger = tipped past vertical"),
    "trunk_roll": ("float, rad", "0 = level, positive = right side down"),
    "trunk_height": ("float, m", "height of the trunk centre above the floor (about 0.27 standing)"),
    "head_height": ("float, m", "height of a point at the front of the head above the floor, 0 = on it"),
    "foot_height": ("dict, m", "keys 'FR', 'FL', 'RR', 'RL' (Front/Rear, Right/Left): clearance "
                    "under each foot, 0 = touching the floor"),
    "foot_contact": ("dict of bool", "same keys; True when foot_height < 0.01"),
    "base_lin_vel": ("(vx, vy, vz), m/s", "trunk velocity in the heading frame: vx = forward (the way "
                     "the nose points, seen from above), vy = to the left, vz = up"),
    "base_ang_vel": ("(wx, wy, wz), rad/s", "trunk angular velocity in the trunk frame; "
                     "+wy = nose moving down, +wx = right side moving down"),
    "joint_pos": ("dict, rad", "keys '<leg>_hip_joint' (abduction), '<leg>_thigh_joint', "
                  "'<leg>_calf_joint' (knee)"),
    "joint_vel": ("dict, rad/s", "same keys as joint_pos"),
    "upright": ("float, -1 to 1", "z component of the trunk's up axis; 1 = level, 0 = vertical"),
}


@dataclass(frozen=True)
class State:
    trunk_pitch: float
    trunk_roll: float
    trunk_height: float
    head_height: float
    foot_height: dict
    foot_contact: dict
    base_lin_vel: tuple
    base_ang_vel: tuple
    joint_pos: dict
    joint_vel: dict
    upright: float

    def readonly(self):
        """A copy whose dicts cannot be written to."""
        values = {k: MappingProxyType(dict(v)) if isinstance(v, dict) else v
                  for k, v in vars(self).items()}
        return State(**values)


def make_state(model, qpos, qvel=None):
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    if qvel is not None:
        data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    return state_from_data(model, data)


class _Index:
    """Names resolved once per model, so training can build a State every step cheaply."""

    def __init__(self, model):
        self.trunk = model.body("trunk").id
        self.head = model.site("head").id
        self.feet = {leg: model.site(leg).id for leg in LEGS}
        joints = [model.joint(j) for j in range(model.njnt) if model.joint(j).name.endswith("_joint")]
        self.joints = [(j.name, int(j.qposadr[0]), int(j.dofadr[0])) for j in joints]


_INDEX = {}


def state_from_data(model, data):
    """The State of an MjData whose positions are current, i.e. after mj_forward or mj_kinematics.

    After mj_step alone, body and site positions still describe the state before its last
    physics step (2 ms behind qpos/qvel); the training environment calls mj_forward first."""
    ix = _INDEX.get(id(model))
    if ix is None or ix[0] is not model:
        ix = _INDEX[id(model)] = (model, _Index(model))
    ix = ix[1]
    r = data.xmat[ix.trunk].reshape(3, 3)
    side = math.copysign(1.0, r[2, 2])  # negative once tipped past vertical
    level = math.hypot(r[2, 1], r[2, 2])
    heights = {leg: max(0.0, float(data.site_xpos[i][2]) - FOOT_RADIUS) for leg, i in ix.feet.items()}
    qpos, qvel = data.qpos, data.qvel
    # heading: the trunk's x axis seen from above, reversed once tipped past vertical (where that
    # axis points back), so "forward" stays the way the robot faces however it has turned
    hx, hy = r[0, 0] * side, r[1, 0] * side
    norm = math.hypot(hx, hy)
    if norm < 1e-9:   # nose straight down: fall back on the trunk's z axis, which then points forward
        hx, hy = r[0, 2], r[1, 2]
        norm = math.hypot(hx, hy) or 1.0
    hx, hy = hx / norm, hy / norm
    vx, vy = float(qvel[0]), float(qvel[1])
    return State(
        trunk_pitch=math.atan2(-r[2, 0], side * level),
        trunk_roll=math.atan2(side * r[2, 1], side * r[2, 2]) if level > 1e-6 else 0.0,
        trunk_height=float(data.xpos[ix.trunk][2]),
        head_height=max(0.0, float(data.site_xpos[ix.head][2])),
        foot_height=heights,
        foot_contact={leg: h < CONTACT_HEIGHT for leg, h in heights.items()},
        base_lin_vel=(hx * vx + hy * vy, -hy * vx + hx * vy, float(qvel[2])),
        base_ang_vel=(float(qvel[3]), float(qvel[4]), float(qvel[5])),
        joint_pos={name: float(qpos[a]) for name, a, _ in ix.joints},
        joint_vel={name: float(qvel[d]) for name, _, d in ix.joints},
        upright=float(r[2, 2]),
    )
