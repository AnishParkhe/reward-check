"""Training in MuJoCo: the environment, the in-process reward, saving, resuming and replaying."""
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
from reward_check.train import Actor, _batch_size, load_reward, make_env_class, play  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
TRAINED = Path(__file__).resolve().parent.parent / "trained"
GOOD = str(EXAMPLES / "tip_up_reward_good.py")


def test_state_from_live_data_matches_make_state(go1):
    import mujoco
    model = load_model(go1, visuals=False)
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("home").qpos
    data.qvel[:] = np.linspace(-0.3, 0.3, model.nv)
    mujoco.mj_forward(model, data)
    assert vars(make_state(model, data.qpos.copy(), data.qvel.copy())) == vars(state_from_data(model, data))


def test_env_reward_sees_the_state_after_the_step(go1):
    """After a step the bodies are up to date: the State equals one rebuilt from qpos/qvel."""
    Env = make_env_class()
    env = Env(Path(GOOD).read_text(), "tip_up", go1)
    env.reset(seed=3)
    env.step(np.full(12, 0.7))
    fresh = make_state(env.model, env.data.qpos.copy(), env.data.qvel.copy())
    assert vars(fresh) == vars(state_from_data(env.model, env.data))


def test_in_process_reward_keeps_the_sandbox_rules():
    with pytest.raises(RewardError):
        load_reward("import os\ndef reward(s):\n    return {'x': 1.0}\n")
    with pytest.raises(RewardError):
        load_reward("def reward(s):\n    while True:\n        pass\n")


def test_in_process_reward_clips_runaway_and_nan_terms(go1):
    model = load_model(go1, visuals=False)
    terms = load_reward("def reward(s):\n    return {'big': 1e9, 'nan': float('nan'), 'ok': -0.5}\n")
    state = make_state(model, model.key("home").qpos)
    assert terms(state) == terms(state) == {"big": 50.0, "nan": 0.0, "ok": -0.5}   # slow then fast path


def test_in_process_reward_still_rejects_bad_output_after_the_first_call(go1):
    model = load_model(go1, visuals=False)
    terms = load_reward("def reward(s):\n    return {'x': 1.0} if s.trunk_height > 0.2 else 5\n")
    terms(make_state(model, model.key("home").qpos))
    low = model.key("home").qpos.copy()
    low[2] = 0.1
    with pytest.raises(RewardError, match="dict"):
        terms(make_state(model, low))


def test_env_steps_and_reports_the_reward_terms(go1):
    Env = make_env_class()
    env = Env(Path(GOOD).read_text(), "tip_up", go1)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (46,) and np.isfinite(obs).all()
    obs, r, term, trunc, info = env.step(np.zeros(12))
    assert math.isclose(r, sum(info["terms"].values())) and not term and not trunc


def test_hold_and_walk_start_from_their_handstand_pose(go1):
    Env = make_env_class()
    for stage in ("hold", "walk"):
        env = Env((EXAMPLES / "hold_reward_good.py").read_text(), stage, go1)
        env.reset(seed=0)
        s = state_from_data(env.model, env.data)
        assert math.degrees(s.trunk_pitch) > 50 and not (s.foot_contact["RR"] or s.foot_contact["RL"])


def test_a_trunk_on_the_floor_ends_the_episode(go1):
    import mujoco
    Env = make_env_class()
    env = Env(Path(GOOD).read_text(), "tip_up", go1)
    env.reset(seed=0)
    env.data.qpos[2] = 0.12            # flipped onto its back, just above the floor
    env.data.qpos[3:7] = [0, 1, 0, 0]
    mujoco.mj_forward(env.model, env.data)
    assert any(env.step(np.zeros(12))[2] for _ in range(25))


@pytest.mark.parametrize("rollout", [4096, 4104, 1536, 64])
def test_batch_size_divides_the_rollout(rollout):
    b = _batch_size(rollout)
    assert rollout % b == 0 and b <= 512


def _train(go1, out, *extra, reward=GOOD, steps="1024"):
    return main(["train", "--stage", "tip_up", reward, "--out", str(out), "--steps", steps, "--envs", "1",
                 "--model-dir", str(go1), *extra])


def test_train_refuses_a_reward_that_fails_the_check(go1, tmp_path, capsys):
    rc = main(["train", "--stage", "walk", str(EXAMPLES / "walk_reward_swapped_legs.py"),
               "--out", str(tmp_path / "p"), "--steps", "64", "--envs", "1", "--model-dir", str(go1)])
    assert rc == 1 and "fails the check" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


def test_train_then_play_end_to_end(go1, tmp_path):
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["stage"] == "tip_up" and run["steps"] >= 1024 and run["seed"] == 0
    assert json.loads((out / "check.json").read_text())["passed"]
    assert len((out / "history.jsonl").read_text().splitlines()) >= 1
    # play uses only actor.pt and obs_norm.npz, never the pickles
    (out / "policy.zip").rename(tmp_path / "policy.zip")
    (out / "vecnormalize.pkl").rename(tmp_path / "vecnormalize.pkl")
    assert main(["play", str(out), "--episodes", "1", "--json", str(tmp_path / "r.json"),
                 "--model-dir", str(go1)]) == 0
    result = json.loads((tmp_path / "r.json").read_text())[0]
    assert {"return", "steps", "fell", "seconds_on_front_feet_only", "pitch_deg_on_front_feet_only",
            "net_turn_deg", "share_of_steps_touching_floor"} <= set(result)


def test_actor_matches_the_trained_policy(go1, tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    Env = make_env_class()
    code = Path(GOOD).read_text()
    norm = VecNormalize.load(str(out / "vecnormalize.pkl"), DummyVecEnv([lambda: Env(code, "tip_up", go1)]))
    norm.training = False
    ppo = PPO.load(str(out / "policy.zip"), device="cpu")
    actor = Actor(out)
    obs = np.random.default_rng(0).normal(size=(20, 46)).astype(np.float32)
    for o in obs:
        want, _ = ppo.predict(norm.normalize_obs(o[None]), deterministic=True)
        assert np.allclose(actor.act(o), want[0], atol=1e-5)


def test_a_used_folder_needs_resume_or_overwrite(go1, tmp_path, capsys):
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    before = (out / "actor.pt").read_bytes()
    assert _train(go1, out) == 2 and "--resume" in capsys.readouterr().err
    assert (out / "actor.pt").read_bytes() == before
    assert _train(go1, out, "--overwrite") == 0
    assert len((out / "history.jsonl").read_text().splitlines()) == 1   # fresh, not appended


def test_resume_continues_and_checks_what_it_resumes(go1, tmp_path, capsys):
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    assert _train(go1, out, "--resume") == 0
    assert json.loads((out / "run.json").read_text())["steps"] >= 2048
    other = tmp_path / "other.py"
    other.write_text(Path(GOOD).read_text() + "\n# changed\n")
    reward_before = (out / "reward.py").read_text()
    assert _train(go1, out, "--resume", reward=str(other)) == 2
    assert "different reward" in capsys.readouterr().err
    assert (out / "reward.py").read_text() == reward_before


def test_resume_of_a_shipped_folder_says_why_and_changes_nothing(go1, tmp_path, capsys):
    import shutil
    shipped = tmp_path / "shipped"
    shutil.copytree(TRAINED / "tip_up_hand_written", shipped)
    before = {p.name: p.read_bytes() for p in shipped.iterdir()}
    assert _train(go1, shipped, "--resume") == 2
    assert "cannot resume" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in shipped.iterdir()} == before


def test_play_refuses_another_stage_and_changes_nothing(go1, capsys):
    shipped = TRAINED / "tip_up_hand_written"
    before = {p.name: p.read_bytes() for p in shipped.iterdir()}
    assert main(["play", str(shipped), "--stage", "walk", "--model-dir", str(go1)]) == 2
    assert "trained on stage tip_up" in capsys.readouterr().err
    assert main(["play", str(shipped), "--episodes", "1", "--model-dir", str(go1)]) == 0
    assert {p.name: p.read_bytes() for p in shipped.iterdir()} == before


def test_play_refuses_a_reward_that_is_not_the_trained_one(go1, tmp_path, capsys):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(TRAINED / "tip_up_hand_written", copy)
    (copy / "reward.py").write_text((copy / "reward.py").read_text() + "\n# edited\n")
    assert main(["play", str(copy), "--model-dir", str(go1)]) == 2
    assert "not the reward" in capsys.readouterr().err


SHIPPED = sorted(p.name for p in TRAINED.iterdir() if (p / "play.json").exists()) if TRAINED.exists() else []


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_results_reproduce(go1, name):
    """trained/<name>/play.json describes what `play` does today, within tolerances.

    Exact numbers depend on the CPU's floating-point kernels (400 steps of contact dynamics amplify
    tiny differences), so the behaviour is compared, not the digits: falls, time on the front feet,
    pitch while on them and how fast it gets there. Turning and drift are left out: they vary most.
    """
    folder = TRAINED / name
    saved = json.loads((folder / "play.json").read_text())
    _, now, _ = play(folder, episodes=len(saved), model_dir=go1)
    for was, new in zip(saved, now):
        assert new["fell"] == was["fell"]
        assert abs(new["steps"] - was["steps"]) <= (40 if was["fell"] else 0)
        assert abs(new["seconds_on_front_feet_only"] - was["seconds_on_front_feet_only"]) <= 0.5
        if was["seconds_on_front_feet_only"] >= 1:
            pw, pn = was["pitch_deg_on_front_feet_only"], new["pitch_deg_on_front_feet_only"]
            assert abs(pn["median"] - pw["median"]) <= 6
            assert abs(pn["share_40_or_more"] - pw["share_40_or_more"]) <= 0.15
        if was["seconds_to_front_feet_only"] is not None:
            assert abs((new["seconds_to_front_feet_only"] or 99) - was["seconds_to_front_feet_only"]) <= 0.2


def test_a_reward_error_during_training_names_its_line(go1):
    model = load_model(go1, visuals=False)
    terms = load_reward("def reward(s):\n    h = s.trunk_height\n    return {'x': 1.0 / (h - 0.1)}\n")
    terms(make_state(model, model.key("home").qpos))   # fine, and fixes the fast path
    low = model.key("home").qpos.copy()
    low[2] = 0.1
    with pytest.raises(RewardError, match="ZeroDivisionError at line 3"):
        terms(make_state(model, low))


@pytest.mark.parametrize("args", [["--seed", "-1"], ["--steps", "0"], ["--envs", "0"]])
def test_train_rejects_nonsense_numbers(go1, tmp_path, args):
    with pytest.raises(SystemExit):
        main(["train", "--stage", "tip_up", GOOD, "--out", str(tmp_path / "p"), *args])


def test_play_explains_a_folder_that_is_not_a_run(go1, tmp_path, capsys):
    (tmp_path / "run.json").write_text("{}")
    assert main(["play", str(tmp_path), "--model-dir", str(go1)]) == 2
    assert "not a folder made by `train`" in capsys.readouterr().err


def _interrupt(go1, out, after_s, envs="4"):
    """Start a long training run, send Ctrl-C to its whole process group after after_s seconds."""
    import os
    import signal
    import subprocess
    import sys
    import time
    proc = subprocess.Popen([sys.executable, "-m", "reward_check", "train", "--stage", "tip_up", GOOD,
                             "--out", str(out), "--steps", "10000000", "--envs", envs, "--model-dir", str(go1)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, text=True)
    time.sleep(after_s)
    os.killpg(proc.pid, signal.SIGINT)
    try:
        _, err = proc.communicate(timeout=60)   # a hang fails here
    except subprocess.TimeoutExpired:   # say which processes were still there, to tell a hung main
        tree = subprocess.run(["ps", "-o", "pid,ppid,stat,wchan:20,cmd", "-g", str(proc.pid)],
                              capture_output=True, text=True).stdout   # process from a leftover child
        os.killpg(proc.pid, signal.SIGKILL)
        pytest.fail(f"no exit within 60 s of Ctrl-C at {after_s} s; processes left:\n{tree}")
    return proc.returncode, err


def test_ctrl_c_during_startup_says_nothing_was_saved(go1, tmp_path):
    rc, err = _interrupt(go1, tmp_path / "p", 2.5)   # after the imports, during the check and set-up
    assert rc == 130 and "Traceback" not in err
    assert "nothing was saved" in err or "progress saved" in err   # depends on how far start-up got
    if "nothing was saved" in err:
        assert not (tmp_path / "p" / "actor.pt").exists()


@pytest.mark.parametrize("after_s", [6, 9, 12])
def test_ctrl_c_during_training_saves_and_exits(go1, tmp_path, after_s):
    """At several moments, so some interrupts land in the middle of collecting a step."""
    out = tmp_path / "p"
    rc, err = _interrupt(go1, out, after_s)
    assert rc == 130 and "Traceback" not in err, err
    if "progress saved" in err:
        run = json.loads((out / "run.json").read_text())
        assert run["steps"] > 0 and (out / "actor.pt").exists()
        assert not list(out.glob("*.partial*"))
        assert _train(go1, out, "--resume") == 0
    else:
        assert "nothing was saved" in err


def test_init_from_itself_is_refused_and_destroys_nothing(go1, tmp_path, capsys):
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    assert _train(go1, out, "--overwrite", "--init-from", str(out)) == 2
    assert "another folder" in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_a_broken_init_from_loses_nothing(go1, tmp_path, capsys):
    out, donor = tmp_path / "p", tmp_path / "donor"
    assert _train(go1, out) == 0
    donor.mkdir()
    (donor / "policy.zip").write_bytes(b"not a zip")
    (donor / "vecnormalize.pkl").write_bytes(b"nope")
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    assert _train(go1, out, "--overwrite", "--init-from", str(donor)) == 2
    assert "cannot load" in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_init_from_starts_from_the_donor_network(go1, tmp_path):
    donor, out = tmp_path / "donor", tmp_path / "p"
    assert _train(go1, donor) == 0
    assert _train(go1, out, "--init-from", str(donor), steps="64") == 0
    assert json.loads((out / "run.json").read_text())["init_from"] == "donor"


def test_resume_refuses_a_different_episode_ending(go1, tmp_path, capsys):
    out = tmp_path / "p"
    assert _train(go1, out) == 0
    assert _train(go1, out, "--resume", "--end-on-leg-contact") == 2
    assert "without --end-on-leg-contact" in capsys.readouterr().err


def test_thumbnails_keep_the_plain_floor_and_videos_get_the_checkered_one(go1):
    """The pose thumbnails find contact spots by comparing with a plain floor colour."""
    import mujoco
    plain, video = load_model(go1, visuals=True), load_model(go1, visuals=True, video=True)
    floor = plain.geom("floor").id
    assert plain.geom_matid[floor] == -1 and plain.ntex == video.ntex - 1
    assert video.geom_matid[floor] >= 0
    assert plain.light_mode[0] == mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    assert video.light_mode[0] == mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM


def test_a_double_ctrl_c_still_reports_the_save(go1, tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time
    out = tmp_path / "p"
    proc = subprocess.Popen([sys.executable, "-m", "reward_check", "train", "--stage", "tip_up", GOOD,
                             "--out", str(out), "--steps", "10000000", "--envs", "4", "--model-dir", str(go1)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, text=True)
    time.sleep(9)
    os.killpg(proc.pid, signal.SIGINT)
    time.sleep(0.025)
    os.killpg(proc.pid, signal.SIGINT)
    try:
        _, err = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        pytest.fail("no exit within 60 s")
    assert "nothing was saved" not in err or not (out / "run.json").exists(), err
    if (out / "run.json").exists():
        assert "saved" in err and str(json.loads((out / "run.json").read_text())["steps"]) in err.replace(",", "")


def _children(pid):
    import os
    kids = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as f:
                    if int(f.read().rsplit(")", 1)[1].split()[1]) == pid:
                        kids.append(int(entry))
            except (OSError, ValueError, IndexError):
                pass
    return kids


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="reads /proc")
@pytest.mark.parametrize("delay", [0.0, 0.3])
def test_ctrl_c_while_the_workers_start_is_quiet(go1, tmp_path, delay):
    import os
    import signal
    import subprocess
    import sys
    import time
    proc = subprocess.Popen([sys.executable, "-m", "reward_check", "train", "--stage", "tip_up", GOOD,
                             "--out", str(tmp_path / "p"), "--steps", "10000000", "--envs", "8",
                             "--model-dir", str(go1)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, text=True)
    deadline = time.time() + 60
    while not _children(proc.pid) and time.time() < deadline:   # the first worker or forkserver exists
        time.sleep(0.01)
    time.sleep(delay)
    os.killpg(proc.pid, signal.SIGINT)
    try:
        _, err = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        pytest.fail("no exit within 60 s")
    assert proc.returncode == 130 and "Traceback" not in err, err


def test_velocity_is_in_the_heading_frame_so_turning_does_not_change_forward(go1):
    """Same body-frame motion, robot turned 180 degrees: the reward must see the same 'forward'."""
    import mujoco
    from reward_check.state import make_state
    model = load_model(go1, visuals=False)
    q = model.key("home").qpos.copy()
    v = np.zeros(model.nv)
    v[0] = 0.4                                   # world +x while facing +x: forward
    a = make_state(model, q, v)
    q2 = q.copy()
    q2[3:7] = [0, 0, 0, 1]                       # turned 180 degrees about z
    v2 = v.copy()
    v2[0] = -0.4                                 # world -x while facing -x: still forward
    b = make_state(model, q2, v2)
    assert a.base_lin_vel[0] == pytest.approx(0.4, abs=1e-9)
    assert b.base_lin_vel[0] == pytest.approx(0.4, abs=1e-9)
    assert b.base_lin_vel[1] == pytest.approx(0.0, abs=1e-9)


def test_forward_stays_forward_when_tipped_past_vertical(go1):
    """Past vertical the trunk's x axis points back; 'forward' must not flip as it crosses."""
    import mujoco
    from reward_check.state import make_state
    model = load_model(go1, visuals=False)
    out = []
    for deg in (80, 100):
        q = model.key("home").qpos.copy()
        half = math.radians(deg) / 2
        q[3:7] = [math.cos(half), 0, math.sin(half), 0]   # nose down about +y
        v = np.zeros(model.nv)
        v[0] = 0.3
        out.append(make_state(model, q, v).base_lin_vel[0])
    assert out[0] == pytest.approx(0.3, abs=1e-9) and out[1] == pytest.approx(0.3, abs=1e-9)


def test_play_zero_actions_is_a_baseline_and_writes_valid_json(go1, tmp_path):
    out = tmp_path / "r.json"
    assert main(["play", str(TRAINED / "tip_up_hand_written"), "--zero-actions", "--episodes", "1",
                 "--json", str(out), "--model-dir", str(go1)]) == 0
    text = out.read_text()
    assert "NaN" not in text
    r = json.loads(text)[0]
    assert r["seconds_on_front_feet_only"] == 0.0 and r["pitch_deg_on_front_feet_only"]["median"] is None
    assert {"net_displacement_m", "path_m", "sideways_m"} <= set(r)


def test_check_warns_when_every_pose_scores_below_zero(stages):
    from reward_check.check import check
    report = check("def reward(s):\n    return {'pitch': -abs(s.trunk_pitch - 1.2) - 0.1}\n", stages["tip_up"])
    assert any(f["kind"] == "all_negative" and f["level"] == "yellow" for f in report["flags"])
    fine = check(Path(GOOD).read_text(), stages["tip_up"])
    assert not any(f["kind"] == "all_negative" for f in fine["flags"])


@pytest.mark.parametrize("after_s", [0.3, 0.6, 0.85, 1.1, 1.5])
def test_ctrl_c_while_importing_exits_130_without_a_traceback(go1, tmp_path, after_s):
    """Ctrl-C can land inside `import mujoco` or `import torch` (Python 3.11 then exited -2 or 1)."""
    rc, err = _interrupt(go1, tmp_path / "p", after_s)
    assert rc == 130 and "Traceback" not in err, (rc, err)
