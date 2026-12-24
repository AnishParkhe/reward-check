"""Train the Go1 in MuJoCo with PPO on an LLM-written reward, and replay what was learned.

Needs the `[train]` extra (gymnasium, stable-baselines3) and PyTorch.

Files in a training folder (`--out`):
  run.json          stage, seed, simulations, steps, versions, the reward's sha256
  reward.py         the reward that was trained on
  check.json        what `reward-check score` said about it
  history.jsonl     mean return and episode length after each PPO update
  actor.pt          the policy network that acts (plain tensors, loaded with weights_only=True)
  obs_norm.npz      the observation normaliser (plain arrays)
  policy.zip, vecnormalize.pkl   everything needed to --resume. These are pickles: resume only
                    from folders you made yourself. `play` never opens them.
"""
import builtins
import contextlib
import hashlib
import json
import math
import os
import signal
import time
import types
from pathlib import Path

import numpy as np

from . import __version__
from .sandbox import BUILTINS, MATH, MAX_TERMS, RewardError, _score, validate
from .state import state_from_data

CONTROL_DT = 0.02          # 50 Hz policy, 10 physics steps of 2 ms
EPISODE_STEPS = 400        # 8 s
ACTION_SCALE = 0.6         # rad around the start pose per unit of action
START_POSES = {"tip_up": "stand", "hold": "handstand_steady", "walk": "handstand_planted"}
TERM_CLIP = 50.0           # one runaway term cannot dominate a PPO batch
NET_ARCH = (256, 128)
OBS_SIZE = 46
CHECKPOINT_EVERY = 100_000  # steps between saves during training
TRAIN_FILES = ("run.json", "reward.py", "check.json", "history.jsonl", "actor.pt", "obs_norm.npz",
               "policy.zip", "vecnormalize.pkl")

class TrainingInterrupted(KeyboardInterrupt):
    """Ctrl-C during training; saved_steps is the step count of the last save, or None."""

    def __init__(self, saved_steps):
        super().__init__()
        self.saved_steps = saved_steps


def _stop_workers(venv):
    """Terminate simulation processes without talking to them: after an interrupt a worker's reply
    may already have been consumed, and VecEnv.close() would then wait for it forever."""
    base = venv
    while base is not None and hasattr(base, "venv"):
        base = base.venv
    for proc in getattr(base, "processes", []):
        proc.terminate()
    for proc in getattr(base, "processes", []):
        proc.join(timeout=5)
    if base is not None and hasattr(base, "closed"):
        base.closed = True


def _replace(path, write):
    """Write a file through a temporary name, so an interrupt never leaves half a file."""
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    write(tmp)
    tmp.replace(path)


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_reward(code):
    """Checked source -> a function from State to {term: float}, for use millions of times.

    The code passes the same AST rules as the sandbox (no imports, no while loops, no dunder
    access), but runs in this process with no timeout or memory limit: train only rewards you
    have scored first. Term names are validated on the first call (and whenever they change);
    after that only the values are converted. Values are clipped to +-50, NaN and None count as 0.
    """
    namespace = {"__builtins__": {n: getattr(builtins, n) for n in BUILTINS},
                 "math": types.SimpleNamespace(**MATH)}
    exec(validate(code), namespace)
    fn = namespace["reward"]
    known = [None]

    def clip(v):
        return 0.0 if v is None or not math.isfinite(v) else max(-TERM_CLIP, min(TERM_CLIP, v))

    def terms(state):
        try:
            out = fn(state.readonly())
        except Exception as e:   # same message `score` would give, with the reward's line number
            line, trace = "?", e.__traceback__
            while trace:
                if trace.tb_frame.f_code.co_filename == "<reward>":
                    line = trace.tb_lineno
                trace = trace.tb_next
            raise RewardError(f"the reward raised {type(e).__name__} at line {line}: {e}"[:300]) from None
        if isinstance(out, dict) and known[0] is not None and out.keys() == known[0]:
            try:
                return {k: clip(float(v) if isinstance(v, (int, float)) else None) for k, v in out.items()}
            except (TypeError, ValueError, OverflowError):
                pass
        checked = _score(lambda _: out, state)   # full validation and sanitising, as in `score`
        if "error" in checked:
            raise RewardError(checked["error"])
        if len(checked["terms"]) <= MAX_TERMS and list(checked["terms"]) == [str(k) for k in out]:
            known[0] = out.keys()
        return {k: clip(v) for k, v in checked["terms"].items()}
    return terms


def start_qpos(model, stage_name):
    """qpos of the stage's start pose, from the stage's keyframe file (the poses `score` uses)."""
    from .poses import load_stage
    stage = load_stage(model, stage_name)
    pose = next(p for p in stage.poses if p.name == START_POSES[stage_name])
    return np.array(pose.qpos, dtype=float)


def make_env_class():
    import gymnasium as gym
    import mujoco

    class Go1Env(gym.Env):
        """Observation (46): gravity in the trunk frame, trunk angular and linear velocity, joint
        angles and speeds, the last action, trunk height. Action (12): joint targets around the
        start pose. An episode is 8 s and ends early when the trunk touches the floor."""
        metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CONTROL_DT)}

        def __init__(self, code, stage, model_dir=None, visuals=False, end_on_leg_contact=False):
            from .model import load_model
            self.model = load_model(model_dir, visuals=visuals, video=visuals)
            self.data = mujoco.MjData(self.model)
            self.reward_terms = load_reward(code)
            self.stage = stage
            self.q0 = start_qpos(self.model, stage)
            self.substeps = round(CONTROL_DT / self.model.opt.timestep)
            lo, hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
            self.ctrl_lo, self.ctrl_hi = lo.copy(), hi.copy()
            joints = self.model.actuator_trnid[:, 0]
            self.jnt_q = self.model.jnt_qposadr[joints].copy()
            self.jnt_v = self.model.jnt_dofadr[joints].copy()
            self.default = np.clip(self.q0[self.jnt_q], lo, hi)
            self.trunk = self.model.body("trunk").id
            self.floor = self.model.geom("floor").id
            self.trunk_geoms = {g for g in range(self.model.ngeom)
                                if self.model.geom_bodyid[g] == self.trunk and self.model.geom_contype[g]}
            # with end_on_leg_contact, thighs, shins and hips count as a fall too (only feet may touch)
            self.end_on_leg_contact = end_on_leg_contact
            self.leg_geoms = {g for g in range(self.model.ngeom) if self.model.geom_contype[g]
                              and g != self.floor and g not in self.trunk_geoms
                              and self.model.geom(g).name not in ("FR", "FL", "RR", "RL")}
            self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
            self.last_action = np.zeros(self.model.nu)
            self.t = 0
            self.renderer = None

        def _obs(self):
            d = self.data
            r = d.xmat[self.trunk].reshape(3, 3)
            gravity = -r[2]                      # world down, in the trunk frame
            lin = r.T @ d.qvel[0:3]
            return np.concatenate([gravity, d.qvel[3:6] * 0.25, lin, d.qpos[self.jnt_q] - self.default,
                                   d.qvel[self.jnt_v] * 0.05, self.last_action,
                                   [d.xpos[self.trunk][2]]]).astype(np.float32)

        def trunk_on_floor(self):
            d = self.data
            ending = self.trunk_geoms | self.leg_geoms if self.end_on_leg_contact else self.trunk_geoms
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 == self.floor and c.geom2 in ending) or (c.geom2 == self.floor and c.geom1 in ending):
                    return True
            return False

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.q0
            self.data.qpos[7:] += self.np_random.uniform(-0.05, 0.05, self.model.nq - 7)
            self.data.ctrl[:] = np.clip(self.data.qpos[self.jnt_q], self.ctrl_lo, self.ctrl_hi)
            mujoco.mj_forward(self.model, self.data)
            self.last_action[:] = 0
            self.t = 0
            return self._obs(), {}

        def step(self, action):
            action = np.clip(np.asarray(action, dtype=float), -1, 1)
            self.data.ctrl[:] = np.clip(self.default + ACTION_SCALE * action, self.ctrl_lo, self.ctrl_hi)
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
            # mj_step leaves positions computed for the state before its last substep; bring the
            # bodies, sites and contacts up to date so the reward sees the state it is paid for
            mujoco.mj_forward(self.model, self.data)
            self.last_action = action
            self.t += 1
            terms = self.reward_terms(state_from_data(self.model, self.data))
            fell = self.trunk_on_floor() or not np.isfinite(self.data.qpos).all()
            truncated = self.t >= EPISODE_STEPS
            return self._obs(), float(sum(terms.values())), bool(fell), truncated, {"terms": terms}

        def render(self):
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, 360, 480)
                self.camera = mujoco.MjvCamera()
                self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                self.camera.distance, self.camera.elevation = 1.8, -18
            # follows the robot's position, not its heading, so turning and drift are visible
            self.camera.azimuth = 120
            self.camera.lookat[:] = self.data.xpos[self.trunk]
            self.renderer.update_scene(self.data, self.camera)
            return self.renderer.render()

        def close(self):
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None

    return Go1Env


def _batch_size(rollout, target=512):
    """The largest batch size <= target that divides the rollout (avoids a truncated mini-batch)."""
    return next(b for b in range(min(target, rollout), 0, -1) if rollout % b == 0)


def _export(model, venv, out):
    """The acting network as plain tensors, and the normaliser as plain arrays."""
    import torch
    state = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()
             if k.startswith(("mlp_extractor.policy_net.", "action_net."))}
    _replace(out / "actor.pt", lambda p: torch.save(state, p))
    rms = venv.obs_rms

    def norm(p):
        with open(p, "wb") as f:
            np.savez(f, mean=rms.mean, var=rms.var, clip=np.array(venv.clip_obs), epsilon=np.array(venv.epsilon))
    _replace(out / "obs_norm.npz", norm)


def check_out_dir(out, code, stage, resume, overwrite):
    """Refuse anything that would lose or mix up a previous run. Raises ValueError, writes nothing."""
    out = Path(out)
    present = [f for f in TRAIN_FILES if (out / f).exists()]
    if resume:
        missing = [f for f in ("run.json", "policy.zip", "vecnormalize.pkl") if not (out / f).exists()]
        if missing:
            raise ValueError(f"cannot resume from {out}: missing {', '.join(missing)} (only a folder made "
                             "by `train` can be resumed; trained/ ships actor.pt alone, for play)")
        run = json.loads((out / "run.json").read_text())
        if run.get("stage") != stage:
            raise ValueError(f"{out} was trained on stage {run.get('stage')}, not {stage}")
        if run.get("reward_sha256") != sha256(code):
            raise ValueError(f"{out} was trained on a different reward; resume with the same file")
        return run
    if present and not overwrite:
        raise ValueError(f"{out} already holds a training run ({', '.join(present)}); pass --resume to "
                         "continue it or --overwrite to replace it")
    return None


def train(code, stage, out_dir, steps, n_envs=8, model_dir=None, seed=0, resume=False, overwrite=False,
          check_report=None, end_on_leg_contact=False, init_from=None, log=print):
    """PPO from scratch, or continued with resume. Saves every CHECKPOINT_EVERY steps and on Ctrl-C.

    Ctrl-C raises TrainingInterrupted, whose saved_steps says whether (and how far) progress was saved.
    """
    state = {"venv": None, "save": None, "saved": [None]}
    try:
        return _train(state, code, stage, out_dir, steps, n_envs, model_dir, seed, resume, overwrite,
                      check_report, end_on_leg_contact, init_from, log)
    except KeyboardInterrupt:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl-C must not cut the save short
        try:
            if state["save"] is not None:
                with contextlib.suppress(Exception):
                    state["save"]()
            _stop_workers(state["venv"])
        finally:
            signal.signal(signal.SIGINT, previous)
        raise TrainingInterrupted(state["saved"][0]) from None


def _train(state, code, stage, out_dir, steps, n_envs, model_dir, seed, resume, overwrite, check_report,
           end_on_leg_contact, init_from, log):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    if steps < 1 or n_envs < 1:
        raise ValueError("--steps and --envs must be at least 1")
    out = Path(out_dir)
    previous = check_out_dir(out, code, stage, resume, overwrite)
    if previous is not None:
        recorded = bool(previous.get("end_on_leg_contact", False))
        if end_on_leg_contact and not recorded:
            raise ValueError(f"{out} was trained without --end-on-leg-contact; a resumed run keeps its "
                             "original episode endings")
        end_on_leg_contact = recorded
    donor = None
    if init_from is not None:
        if resume:
            raise ValueError("--init-from starts a new run; it cannot be combined with --resume")
        if Path(init_from).resolve() == out.resolve():
            raise ValueError("--init-from must be another folder than --out")
        missing = [f for f in ("policy.zip", "vecnormalize.pkl") if not (Path(init_from) / f).exists()]
        if missing:
            raise ValueError(f"--init-from {init_from}: missing {', '.join(missing)} (only a folder made by "
                             "`train` has them; the folders in trained/ ship the acting network alone)")
        # load the donor now, before --overwrite deletes anything, so a bad donor loses nothing
        from stable_baselines3.common.save_util import load_from_zip_file
        try:
            _, params, _ = load_from_zip_file(str(Path(init_from) / "policy.zip"), device="cpu")
            import pickle
            with open(Path(init_from) / "vecnormalize.pkl", "rb") as f:
                donor = (params, pickle.load(f).obs_rms)   # your own run's pickle (see the module docstring)
        except Exception as e:
            raise ValueError(f"--init-from {init_from}: cannot load it ({type(e).__name__}: {e})") from None
    load_reward(code)   # a reward that does not even load fails here, before any worker starts
    # each simulation is its own process; more torch threads only contend for the same cores.
    # REWARD_CHECK_TORCH_THREADS=0 keeps PyTorch's default (used by scripts/measure.py as the baseline)
    threads = int(os.environ.get("REWARD_CHECK_TORCH_THREADS", "1"))
    if threads > 0:
        torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    if not resume:
        for f in TRAIN_FILES:
            (out / f).unlink(missing_ok=True)
        (out / "reward.py").write_text(code)
        if check_report is not None:
            (out / "check.json").write_text(json.dumps(check_report, indent=1))
    Env = make_env_class()

    def factory(i):
        def make():
            if n_envs > 1:   # a worker process: Ctrl-C is handled once, by the trainer
                signal.signal(signal.SIGINT, signal.SIG_IGN)
            env = Env(code, stage, model_dir, end_on_leg_contact=end_on_leg_contact)
            env.reset(seed=seed * 1000 + i)
            return env
        return make

    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    # Hold Ctrl-C while the worker processes start (they and the forkserver inherit the block, so an
    # interrupt cannot land half-way through their imports); a pending one is raised right after.
    blocking = n_envs > 1 and hasattr(signal, "pthread_sigmask")
    if blocking:
        # Python 3.11/3.12 unblock SIGINT when the resource tracker first starts, which would undo
        # the block below; start it first
        from multiprocessing import resource_tracker
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        venv = state["venv"] = vec_cls([factory(i) for i in range(n_envs)])
    finally:
        if blocking:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    if resume:
        venv = state["venv"] = VecNormalize.load(str(out / "vecnormalize.pkl"), venv)
        venv.training = True
        model = PPO.load(str(out / "policy.zip"), env=venv, device="cpu")
    else:
        venv = state["venv"] = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        n_steps = max(64, 4096 // n_envs)
        model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=_batch_size(n_steps * n_envs),
                    n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.0, policy_kwargs={"net_arch": list(NET_ARCH), "log_std_init": -0.5},
                    seed=seed, device="cpu", verbose=0)
        if donor is not None:
            # start from another run's network and observation statistics (e.g. walk from hold)
            try:
                model.set_parameters(donor[0], exact_match=True, device="cpu")
            except Exception as e:
                raise ValueError(f"--init-from {init_from}: its network does not fit this one ({e})") from None
            venv.obs_rms = donor[1]

    import gymnasium
    import mujoco
    import stable_baselines3
    run = previous or {"stage": stage, "seed": seed, "reward_sha256": sha256(code), "steps": 0,
                       "seconds": 0.0, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "end_on_leg_contact": end_on_leg_contact,
                       "init_from": None if init_from is None else Path(init_from).name}
    run.update({"simulations": n_envs, "reward_check": __version__, "mujoco": mujoco.__version__,
                "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__,
                "torch": torch.__version__, "control_hz": int(1 / CONTROL_DT), "episode_steps": EPISODE_STEPS})
    started, base_seconds = time.time(), run["seconds"]
    saved = state["saved"]

    def save():
        if model.num_timesteps == 0:
            return   # nothing learned yet: keep whatever is there
        _replace(out / "policy.zip", lambda p: model.save(str(p)))
        _replace(out / "vecnormalize.pkl", lambda p: venv.save(str(p)))
        _export(model, venv, out)
        run.update(steps=int(model.num_timesteps), seconds=round(base_seconds + time.time() - started, 1))
        _replace(out / "run.json", lambda p: p.write_text(json.dumps(run, indent=1)))
        saved[0] = run["steps"]

    state["save"] = save

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.returns, self.lengths = [], []
            self.ret = np.zeros(n_envs)
            self.len = np.zeros(n_envs)
            self.next_save = CHECKPOINT_EVERY

        def _on_step(self):
            self.ret += [sum(i["terms"].values()) for i in self.locals["infos"]]
            self.len += 1
            for k, done in enumerate(self.locals["dones"]):
                if done:
                    self.returns.append(self.ret[k]); self.lengths.append(self.len[k])
                    self.ret[k] = 0; self.len[k] = 0
            return True

        def _on_rollout_end(self):
            if self.returns:
                row = {"steps": int(self.model.num_timesteps),
                       "seconds": round(base_seconds + time.time() - started, 1),
                       "mean_return": round(float(np.mean(self.returns[-20:])), 2),
                       "mean_length": round(float(np.mean(self.lengths[-20:])), 1)}
                with (out / "history.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                log(f"{row['steps']:>9,} steps  return {row['mean_return']:8.2f}  length {row['mean_length']:5.0f}")
            if self.model.num_timesteps >= self.next_save:
                save()
                self.next_save += CHECKPOINT_EVERY

    try:
        model.learn(total_timesteps=steps, callback=Progress(), reset_num_timesteps=not resume,
                    progress_bar=False)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        raise RewardError("a simulation stopped: the reward probably raised an error on a state the "
                          "poses never reached. Run with --envs 1 to see the error.") from None
    save()
    venv.close()
    return out


class Actor:
    """The trained policy network, rebuilt from actor.pt without unpickling anything."""

    def __init__(self, folder):
        import torch
        state = torch.load(Path(folder) / "actor.pt", map_location="cpu", weights_only=True)
        layers, i = [], 0
        while f"mlp_extractor.policy_net.{i}.weight" in state:
            layers.append((state[f"mlp_extractor.policy_net.{i}.weight"], state[f"mlp_extractor.policy_net.{i}.bias"]))
            i += 2   # Linear, Tanh, Linear, Tanh ...
        self.layers = [(w.numpy(), b.numpy()) for w, b in layers]
        self.head = (state["action_net.weight"].numpy(), state["action_net.bias"].numpy())
        norm = np.load(Path(folder) / "obs_norm.npz", allow_pickle=False)
        self.mean, self.var = norm["mean"], norm["var"]
        self.clip, self.eps = float(norm["clip"]), float(norm["epsilon"])

    def act(self, obs):
        x = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        for w, b in self.layers:
            x = np.tanh(w @ x + b)
        w, b = self.head
        return np.clip(w @ x + b, -1.0, 1.0)


def _contact_part(model, geom):
    body = model.body(model.geom_bodyid[geom]).name
    if model.geom(geom).name in ("FR", "FL", "RR", "RL"):
        return None   # a foot
    if body == "trunk":
        return "trunk"
    leg, part = body[:2], body[3:]
    return ("front" if leg in ("FR", "FL") else "back") + "_" + ("shin" if part == "calf" else part)


def episode(env, actor, seed, frames=None):
    """One deterministic episode; returns the measured summary (and appends (frame, state) pairs)."""
    obs, _ = env.reset(seed=seed)
    total, fell, t = 0.0, False, 0
    front_only, pitch_front_only, to_front_only = 0, [], None
    contacts = {}
    yaw_prev, yaw_total = None, 0.0
    min_head = math.inf
    lift_offs = {"FR": 0, "FL": 0}
    prev_contact = None
    last_xy = start_xy = env.data.xpos[env.trunk][:2].copy()
    path = along_heading = sideways = 0.0
    for t in range(EPISODE_STEPS):
        obs, r, fell, trunc, _ = env.step(actor.act(obs))
        total += r
        s = state_from_data(env.model, env.data)
        fc = s.foot_contact
        if (fc["FR"] or fc["FL"]) and not (fc["RR"] or fc["RL"]):
            front_only += 1
            pitch_front_only.append(math.degrees(s.trunk_pitch))
            if to_front_only is None:
                to_front_only = round((t + 1) * CONTROL_DT, 2)
        if prev_contact is not None:
            for leg in lift_offs:
                lift_offs[leg] += prev_contact[leg] and not fc[leg]
        prev_contact = dict(fc)
        m = env.data.xmat[env.trunk].reshape(3, 3)
        xy = env.data.xpos[env.trunk][:2].copy()
        moved, last_xy = xy - last_xy, xy
        path += float(np.hypot(*moved))
        heading = m[:2, 0] / (np.linalg.norm(m[:2, 0]) + 1e-9)   # where the nose points, on the floor
        along_heading += float(moved @ heading)                       # summed: a turning robot's
        sideways += abs(float(moved @ np.array([-heading[1], heading[0]])))   # "forward" keeps changing
        yaw = math.atan2(m[1, 0], m[0, 0])
        if yaw_prev is not None:
            yaw_total += (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
        yaw_prev = yaw
        min_head = min(min_head, s.head_height)
        touching = set()
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            other = c.geom2 if c.geom1 == env.floor else c.geom1 if c.geom2 == env.floor else None
            if other is not None and (part := _contact_part(env.model, other)):
                touching.add(part)
        for part in touching:
            contacts[part] = contacts.get(part, 0) + 1
        if frames is not None and t % 2 == 0:
            frames.append((env.render(), s))
        if fell or trunc:
            break
    steps = t + 1
    end_xy = env.data.xpos[env.trunk][:2]
    p = np.array(pitch_front_only)

    def stat(fn):   # None (JSON null), not NaN, when it was never on its front feet alone
        return round(float(fn(p)), 1) if len(p) else None
    return {"return": round(total, 2), "steps": steps, "fell": bool(fell),
            "seconds_to_front_feet_only": to_front_only,
            "seconds_on_front_feet_only": round(front_only * CONTROL_DT, 2),
            "pitch_deg_on_front_feet_only": {"min": stat(np.min), "median": stat(np.median),
                                             "max": stat(np.max),
                                             "share_40_or_more": round(float(np.mean(p >= 40)), 2) if len(p) else None},
            "net_turn_deg": round(math.degrees(yaw_total), 1),
            "forward_m": round(float(env.data.qpos[0] - env.q0[0]), 3),
            "net_displacement_m": round(float(np.hypot(*(end_xy - start_xy))), 2),
            "path_m": round(path, 2),
            "along_heading_m": round(along_heading, 2),
            "sideways_m": round(sideways, 2),
            "front_foot_lift_offs": dict(lift_offs),
            "min_head_height_m": round(min_head, 3),
            # parts other than the feet that touched the floor, as a share of the episode's steps
            "share_of_steps_touching_floor": {k: round(v / steps, 3) for k, v in sorted(contacts.items())}}


class ZeroActor:
    """Holds every joint at the start pose (action 0): the baseline a trained policy should beat."""

    def act(self, obs):
        return np.zeros(12)


def play(out_dir, stage=None, video=None, episodes=1, model_dir=None, seed=100, record=False, zero=False):
    """Replay the policy in out_dir without exploration noise. Returns (stage, summaries, frames).

    Reads only run.json, reward.py, actor.pt and obs_norm.npz: no pickles. The stage comes from
    run.json; a different --stage is refused.
    """
    out = Path(out_dir)
    run = json.loads((out / "run.json").read_text())
    missing = [k for k in ("stage", "reward_sha256") if k not in run]
    if missing:
        raise ValueError(f"{out}/run.json lacks {', '.join(missing)}: not a folder made by `train`")
    if run["stage"] not in START_POSES:
        raise ValueError(f"{out}/run.json names an unknown stage {run['stage']!r}")
    if stage is not None and stage != run["stage"]:
        raise ValueError(f"{out} was trained on stage {run['stage']}, not {stage}")
    stage = run["stage"]
    code = (out / "reward.py").read_text()
    if sha256(code) != run.get("reward_sha256"):
        raise ValueError(f"{out}/reward.py is not the reward this policy was trained on")
    if episodes < 1:
        raise ValueError("--episodes must be at least 1")
    actor = ZeroActor() if zero else Actor(out)
    Env = make_env_class()
    env = Env(code, stage, model_dir, visuals=video is not None or record,
              end_on_leg_contact=bool(run.get("end_on_leg_contact", False)))
    frames = [] if video is not None or record else None
    results = [episode(env, actor, seed + ep, frames if ep == 0 else None) for ep in range(episodes)]
    env.close()
    if video is not None and frames:
        write_video([f for f, _ in frames], video)
    return stage, results, frames


def write_video(frames, path, fps=int(1 / CONTROL_DT / 2), hold_s=1.0):
    """H.264, ending on a 1 s hold of the last frame so players do not stop mid-motion."""
    import imageio.v2 as imageio
    frames = list(frames) + [frames[-1]] * int(hold_s * fps)
    imageio.mimsave(str(path), frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
