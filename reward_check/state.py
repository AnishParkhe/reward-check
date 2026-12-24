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
    "base_lin_vel": ("(vx, vy, vz), m/s", "trunk velocity in the world frame; +x is forward"),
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

    r = data.body("trunk").xmat.reshape(3, 3)
    side = math.copysign(1.0, r[2, 2])  # negative once tipped past vertical
    level = math.hypot(r[2, 1], r[2, 2])
    heights = {leg: max(0.0, float(data.site(leg).xpos[2]) - FOOT_RADIUS) for leg in LEGS}
    joints = [model.joint(j) for j in range(model.njnt) if model.joint(j).name]
    joints = [j for j in joints if j.name.endswith("_joint")]
    return State(
        trunk_pitch=math.atan2(-r[2, 0], side * level),
        trunk_roll=math.atan2(side * r[2, 1], side * r[2, 2]) if level > 1e-6 else 0.0,
        trunk_height=float(data.body("trunk").xpos[2]),
        head_height=max(0.0, float(data.site("head").xpos[2])),
        foot_height=heights,
        foot_contact={leg: h < CONTACT_HEIGHT for leg, h in heights.items()},
        base_lin_vel=tuple(float(v) for v in data.qvel[0:3]),
        base_ang_vel=tuple(float(v) for v in data.qvel[3:6]),
        joint_pos={j.name: float(data.qpos[j.qposadr[0]]) for j in joints},
        joint_vel={j.name: float(data.qvel[j.dofadr[0]]) for j in joints},
        upright=float(r[2, 2]),
    )
