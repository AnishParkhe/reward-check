import math

import numpy as np
import pytest

from reward_check.model import LEGS, load_model
from reward_check.keyframes import STAGES
from reward_check.poses import build_pose, load_stage
from reward_check.state import FIELDS, State

HOME = [0, 0.9, -1.8]


def pose(model, **changes):
    spec = {"name": "p", "role": "good", "legs": {leg: HOME for leg in LEGS}, "plant": list(LEGS)}
    return build_pose(model, {**spec, **changes})


def test_home_pose_state(model):
    s = pose(model).state
    assert all(s.foot_contact.values())
    assert max(s.foot_height.values()) < 0.005
    assert abs(s.trunk_pitch) < 1e-6 and abs(s.trunk_roll) < 1e-6
    assert s.upright == pytest.approx(1)
    assert s.trunk_height == pytest.approx(0.27, abs=0.03)
    assert len(s.joint_pos) == 12 and s.joint_pos["RL_calf_joint"] == pytest.approx(-1.8)


@pytest.mark.parametrize("pitch", [-30, 45, 70, 89, 90, 108])
def test_pitch_is_nose_down_positive_and_passes_vertical(model, pitch):
    s = pose(model, pitch_deg=pitch, plant=[]).state
    assert math.degrees(s.trunk_pitch) == pytest.approx(pitch, abs=1e-3)
    assert s.trunk_roll == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("pitch", [0, 70, 108])
def test_roll_is_right_side_down_positive(model, pitch):
    s = pose(model, pitch_deg=pitch, roll_deg=15, plant=[]).state
    assert math.degrees(s.trunk_roll) == pytest.approx(15, abs=1e-3)
    assert math.degrees(s.trunk_pitch) == pytest.approx(pitch, abs=1e-3)


def test_state_fields_are_documented_and_readonly(model):
    state = pose(model).state.readonly()
    assert set(FIELDS) == set(State.__dataclass_fields__)
    with pytest.raises(TypeError):
        state.foot_height["FR"] = 1.0
    with pytest.raises(AttributeError):
        state.trunk_pitch = 1.0


def test_violations_are_reported(model):
    bad_knee = pose(model, legs={leg: [0, 0.9, 0.0] for leg in LEGS})
    assert any("outside" in p for p in bad_knee.problems)
    sunk = pose(model, pitch_deg=70, plant=["RR", "RL"])
    assert any("through the floor" in p for p in sunk.problems)


@pytest.mark.parametrize("name", STAGES)
def test_keyframes_are_physically_valid(stages, name):
    stage = stages[name]
    names = [p.name for p in stage.poses]
    assert len(names) == len(set(names))
    assert set(stage.best) <= set(names)
    assert {n for pair in stage.expect for n in pair} <= set(names)
    for p in stage.poses:
        assert p.role in ("good", "bad")
        assert p.problems == [], p.name


def test_step_velocities_match_kinematics(model, stages):
    """The lifted foot moves the way the pose says and the planted foot does not slide."""
    import mujoco

    poses = {p.name: p for p in stages["walk"].poses}
    for name, stance, swing, direction in (("handstand_step_left", "FR", "FL", 1),
                                           ("handstand_step_right", "FL", "FR", 1),
                                           ("handstand_step_backward", "FR", "FL", -1),
                                           ("handstand_step_reversing", "FR", "FL", -1),
                                           ("handstand_rushing", "FR", "FL", 1)):
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = poses[name].qpos, poses[name].qvel
        mujoco.mj_forward(model, data)
        jacobian, velocity = np.zeros((3, model.nv)), {}
        for leg in (stance, swing):
            mujoco.mj_jacSite(model, data, jacobian, None, model.site(leg).id)
            velocity[leg] = jacobian @ data.qvel
        assert np.abs(velocity[stance]).max() < 0.01
        assert direction * (velocity[swing][0] - data.qvel[0]) > 0.05  # relative to the trunk


@pytest.mark.parametrize("name", STAGES)
def test_model_without_meshes_gives_identical_states(stages, name):
    """Scoring skips the visual meshes for speed; that must not change any number."""
    light = load_stage(load_model(visuals=False), name)
    for full, fast in zip(stages[name].poses, light.poses):
        assert fast.state == full.state and fast.problems == full.problems
        assert np.array_equal(fast.qpos, full.qpos) and np.array_equal(fast.qvel, full.qvel)


def test_hop_is_off_the_floor(stages):
    hop = next(p for p in stages["walk"].poses if p.name == "handstand_hop")
    assert not any(hop.state.foot_contact.values())
    assert min(hop.state.foot_height.values()) == pytest.approx(0.08, abs=0.005)
