"""Training in MuJoCo: the environment, the in-process reward and the train/play commands."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from reward_check.cli import main  # noqa: E402
from reward_check.model import load_model  # noqa: E402
from reward_check.sandbox import RewardError  # noqa: E402
from reward_check.state import make_state, state_from_data  # noqa: E402
from reward_check.train import load_reward, make_env_class  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_state_from_live_data_matches_make_state(go1):
    import mujoco
    model = load_model(go1, visuals=False)
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("home").qpos
    data.qvel[:] = np.linspace(-0.3, 0.3, model.nv)
    mujoco.mj_forward(model, data)
    a, b = make_state(model, data.qpos.copy(), data.qvel.copy()), state_from_data(model, data)
    assert vars(a) == vars(b)


def test_in_process_reward_keeps_the_sandbox_rules():
    with pytest.raises(RewardError):
        load_reward("import os\ndef reward(s):\n    return {'x': 1.0}\n")
    with pytest.raises(RewardError):
        load_reward("def reward(s):\n    while True:\n        pass\n")


def test_in_process_reward_clips_runaway_and_nan_terms(go1):
    model = load_model(go1, visuals=False)
    terms = load_reward("def reward(s):\n    return {'big': 1e9, 'nan': float('nan'), 'ok': -0.5}\n")
    out = terms(make_state(model, model.key("home").qpos))
    assert out == {"big": 50.0, "nan": 0.0, "ok": -0.5}


def test_env_steps_and_reports_the_reward_terms(go1):
    Env = make_env_class()
    env = Env((EXAMPLES / "tip_up_reward_good.py").read_text(), "tip_up", go1)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (46,) and np.isfinite(obs).all()
    obs, r, term, trunc, info = env.step(np.zeros(12))
    assert math.isclose(r, sum(info["terms"].values())) and not term and not trunc
    assert set(info["terms"])  # the example's named terms


def test_hold_and_walk_start_from_their_handstand_pose(go1):
    Env = make_env_class()
    for stage in ("hold", "walk"):
        env = Env((EXAMPLES / "hold_reward_good.py").read_text(), stage, go1)
        env.reset(seed=0)
        s = state_from_data(env.model, env.data)
        assert math.degrees(s.trunk_pitch) > 50 and not (s.foot_contact["RR"] or s.foot_contact["RL"])


def test_a_trunk_on_the_floor_ends_the_episode(go1):
    Env = make_env_class()
    env = Env((EXAMPLES / "tip_up_reward_good.py").read_text(), "tip_up", go1)
    env.reset(seed=0)
    env.data.qpos[2] = 0.12            # flipped onto its back, just above the floor
    env.data.qpos[3:7] = [0, 1, 0, 0]
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    ended = [env.step(np.zeros(12))[2] for _ in range(25)]
    assert any(ended)


def test_train_refuses_a_reward_that_fails_the_check(go1, tmp_path, capsys):
    rc = main(["train", "--stage", "walk", str(EXAMPLES / "walk_reward_swapped_legs.py"),
               "--out", str(tmp_path / "p"), "--steps", "64", "--envs", "1", "--model-dir", str(go1)])
    assert rc == 1 and "fails the check" in capsys.readouterr().err
    assert not (tmp_path / "p" / "policy.zip").exists()


def test_train_then_play_end_to_end(go1, tmp_path):
    out = tmp_path / "p"
    assert main(["train", "--stage", "tip_up", str(EXAMPLES / "tip_up_reward_good.py"), "--out", str(out),
                 "--steps", "1024", "--envs", "1", "--model-dir", str(go1)]) == 0
    assert (out / "policy.zip").exists() and (out / "vecnormalize.pkl").exists()
    assert json.loads((out / "check.json").read_text())["passed"]
    assert main(["play", "--stage", "tip_up", str(out), "--episodes", "1", "--model-dir", str(go1)]) == 0
    result = json.loads((out / "play.json").read_text())[0]
    assert {"return", "steps", "fell", "max_pitch_deg", "seconds_on_front_feet_only"} <= set(result)
