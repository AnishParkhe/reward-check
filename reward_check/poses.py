"""Turn keyframe specs into robot states, with each pose put on the floor."""
import math

import numpy as np

from .keyframes import JOINTS, Pose, make_stage, read_spec
from .model import LEGS
from .state import make_state


def floor_clearance(model, data):
    """Lowest point of each collision geom above the floor, as {geom id: metres}."""
    import mujoco

    floor = model.geom("floor").id
    return {g: mujoco.mj_geomDistance(model, data, floor, g, 10.0, None)
            for g in range(model.ngeom) if g != floor and model.geom_contype[g]}


def build_pose(model, spec):
    import mujoco

    pitch, roll = (math.radians(spec.get(k, 0)) / 2 for k in ("pitch_deg", "roll_deg"))
    qpos = np.array(model.key("home").qpos)
    qpos[0:3] = 0, 0, 1.0
    # pitch about world y (positive = nose down), then roll about the trunk's x axis
    qpos[3:7] = (math.cos(pitch) * math.cos(roll), math.cos(pitch) * math.sin(roll),
                 math.sin(pitch) * math.cos(roll), -math.sin(pitch) * math.sin(roll))
    problems = []
    for leg in LEGS:
        for part, angle in zip(JOINTS, spec["legs"][leg]):
            joint = model.joint(f"{leg}_{part}_joint")
            low, high = joint.range
            if not low <= angle <= high:
                problems.append(f"{joint.name}={angle} is outside [{low:.3f}, {high:.3f}]")
            qpos[joint.qposadr[0]] = angle

    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    # Rest the lowest planted foot on the floor; with no planted feet, the lowest body part.
    planted = [model.geom(leg).id for leg in spec.get("plant", [])]
    clearance = floor_clearance(model, data)
    qpos[2] -= min(clearance[g] for g in (planted or clearance))
    qpos[2] += spec.get("airborne", 0.0)  # metres the whole robot is off the floor (a hop)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    for g, dist in floor_clearance(model, data).items():
        if dist < -0.005:
            body = model.body(model.geom_bodyid[g]).name
            problems.append(f"{body} goes {-dist * 1000:.0f} mm through the floor")

    qvel = np.zeros(model.nv)
    vel = spec.get("vel", {})
    qvel[0:3] = vel.get("lin", (0, 0, 0))
    qvel[3:6] = vel.get("ang", (0, 0, 0))
    for name, rate in vel.get("joints", {}).items():
        qvel[model.joint(name).dofadr[0]] = rate
    return Pose(spec["name"], spec["role"], spec.get("description", ""),
                make_state(model, qpos, qvel), problems, qpos, qvel)


def build_stage(model, spec):
    return make_stage(spec, [build_pose(model, p) for p in spec["poses"]])


def load_stage(model, source):
    """Compute a built-in stage or a keyframe file without touching the cache."""
    return build_stage(model, read_spec(source)[0])
