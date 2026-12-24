"""Train the Go1 in MuJoCo with PPO on an LLM-written reward that passed `reward-check score`.

The reward runs in this process, millions of times, so it is loaded only after it passed the
sandboxed check (same AST rules, no imports, no while loops); a reward that fails the check is
refused. Needs the `[train]` extra: gymnasium, stable-baselines3 and PyTorch.
"""
import builtins
import json
import math
import time
import types
from pathlib import Path

import numpy as np

from .sandbox import BUILTINS, MATH, RewardError, _score, validate
from .state import state_from_data

CONTROL_DT = 0.02          # 50 Hz policy, 10 physics steps of 2 ms
EPISODE_STEPS = 400        # 8 s
ACTION_SCALE = 0.6         # rad around the start pose per unit of action
START_POSES = {"tip_up": ("stand",), "hold": ("handstand_steady",), "walk": ("handstand_planted",)}
TERM_CLIP = 50.0           # one runaway term cannot dominate a PPO batch


def load_reward(code):
    """The reward function from checked source, ready to call on a State; returns dict of terms."""
    namespace = {"__builtins__": {n: getattr(builtins, n) for n in BUILTINS},
                 "math": types.SimpleNamespace(**MATH)}
    exec(validate(code), namespace)
    fn = namespace["reward"]

    def terms(state):
        out = _score(fn, state)
        if "error" in out:
            raise RewardError(out["error"])
        return {k: (0.0 if v is None or not math.isfinite(v) else max(-TERM_CLIP, min(TERM_CLIP, v)))
                for k, v in out["terms"].items()}
    return terms


def start_qpos(model, stage_name):
    """qpos/qvel of the stage's start pose, taken from its keyframe file (the poses `score` uses)."""
    from .poses import load_stage
    stage = load_stage(model, stage_name)
    want = START_POSES[stage_name]
    pose = next(p for p in stage.poses if p.name in want)
    qvel = pose.qvel if pose.qvel is not None else np.zeros(model.nv)
    return np.array(pose.qpos, dtype=float), np.array(qvel, dtype=float) * 0.0


def make_env_class():
    import gymnasium as gym
    import mujoco

    class Go1Env(gym.Env):
        """Observation: gravity in the trunk frame, trunk angular and linear velocity, joint angles
        and speeds, the last action and trunk height (46 numbers). Action: 12 joint targets."""
        metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CONTROL_DT)}

        def __init__(self, code, stage, model_dir=None, seed=None, visuals=False):
            from .model import load_model
            self.model = load_model(model_dir, visuals=visuals)
            self.data = mujoco.MjData(self.model)
            self.reward_terms = load_reward(code)
            self.stage = stage
            self.q0, self.v0 = start_qpos(self.model, stage)
            self.substeps = round(CONTROL_DT / self.model.opt.timestep)
            lo, hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
            self.ctrl_lo, self.ctrl_hi = lo.copy(), hi.copy()
            self.jnt_q = np.array([self.model.jnt_qposadr[self.model.actuator_trnid[a, 0]]
                                   for a in range(self.model.nu)])
            self.jnt_v = np.array([self.model.jnt_dofadr[self.model.actuator_trnid[a, 0]]
                                   for a in range(self.model.nu)])
            self.default = np.clip(self.q0[self.jnt_q], lo, hi)
            self.trunk = self.model.body("trunk").id
            self.floor = self.model.geom("floor").id
            self.trunk_geoms = {g for g in range(self.model.ngeom)
                                if self.model.geom_bodyid[g] == self.trunk and self.model.geom_contype[g]}
            self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (46,), np.float32)
            self.last_action = np.zeros(self.model.nu)
            self.t = 0
            self.renderer = None
            self.seed_value = seed

        def _obs(self):
            d = self.data
            r = d.xmat[self.trunk].reshape(3, 3)
            gravity = r.T @ np.array([0.0, 0.0, -1.0])
            lin = r.T @ d.qvel[0:3]
            return np.concatenate([gravity, d.qvel[3:6] * 0.25, lin, d.qpos[self.jnt_q] - self.default,
                                   d.qvel[self.jnt_v] * 0.05, self.last_action,
                                   [d.xpos[self.trunk][2]]]).astype(np.float32)

        def _trunk_on_floor(self):
            d = self.data
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 == self.floor and c.geom2 in self.trunk_geoms) or \
                   (c.geom2 == self.floor and c.geom1 in self.trunk_geoms):
                    return True
            return False

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            mujoco.mj_resetData(self.model, self.data)
            noise = self.np_random.uniform(-0.05, 0.05, self.model.nq - 7)
            self.data.qpos[:] = self.q0
            self.data.qpos[7:] += noise
            self.data.qvel[:] = self.v0
            self.data.ctrl[:] = np.clip(self.data.qpos[self.jnt_q], self.ctrl_lo, self.ctrl_hi)
            mujoco.mj_forward(self.model, self.data)
            self.last_action[:] = 0
            self.t = 0
            return self._obs(), {}

        def step(self, action):
            action = np.clip(np.asarray(action, dtype=float), -1, 1)
            self.data.ctrl[:] = np.clip(self.default + ACTION_SCALE * action, self.ctrl_lo, self.ctrl_hi)
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
            self.last_action = action
            self.t += 1
            terms = self.reward_terms(state_from_data(self.model, self.data))
            reward = sum(terms.values())
            fell = self._trunk_on_floor() or not np.isfinite(self.data.qpos).all()
            truncated = self.t >= EPISODE_STEPS
            return self._obs(), float(reward), bool(fell), truncated, {"terms": terms}

        def render(self):
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, 360, 480)
                self.camera = mujoco.MjvCamera()
                self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self.camera.trackbodyid = self.trunk
                self.camera.distance, self.camera.elevation, self.camera.azimuth = 1.6, -12, 120
            self.renderer.update_scene(self.data, self.camera)
            return self.renderer.render()

        def close(self):
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None

    return Go1Env


def train(code, stage, out_dir, steps, n_envs=2, model_dir=None, seed=0, resume=False, log=print):
    """PPO from scratch (or from out_dir/policy.zip with resume). Saves policy, normaliser, log."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.py").write_text(code)
    Env = make_env_class()

    def factory(i):
        return lambda: Env(code, stage, model_dir, seed=seed + i)

    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = vec_cls([factory(i) for i in range(n_envs)])
    if resume and (out / "vecnormalize.pkl").exists():
        venv = VecNormalize.load(str(out / "vecnormalize.pkl"), venv)
        venv.training = True
        model = PPO.load(str(out / "policy.zip"), env=venv, device="cpu")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=2048 // n_envs * 2, batch_size=512, n_epochs=5,
                    learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs={"net_arch": [256, 128], "log_std_init": -0.5}, seed=seed,
                    device="cpu", verbose=0)

    history_path = out / "history.jsonl"

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.started = time.time()
            self.returns, self.lengths = [], []
            self.ret = np.zeros(n_envs)
            self.len = np.zeros(n_envs)

        def _on_step(self):
            r = self.locals["infos"]
            raw = np.array([sum(i["terms"].values()) for i in r])
            self.ret += raw
            self.len += 1
            for k, done in enumerate(self.locals["dones"]):
                if done:
                    self.returns.append(self.ret[k]); self.lengths.append(self.len[k])
                    self.ret[k] = 0; self.len[k] = 0
            return True

        def _on_rollout_end(self):
            if not self.returns:
                return
            row = {"steps": int(self.model.num_timesteps), "seconds": round(time.time() - self.started, 1),
                   "mean_return": round(float(np.mean(self.returns[-20:])), 2),
                   "mean_length": round(float(np.mean(self.lengths[-20:])), 1)}
            with history_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"{row['steps']:>9,} steps  return {row['mean_return']:8.2f}  length {row['mean_length']:5.0f}")

    model.learn(total_timesteps=steps, callback=Log(), reset_num_timesteps=not resume, progress_bar=False)
    model.save(str(out / "policy.zip"))        # everything, for --resume
    model.policy.save(str(out / "actor.pt"))   # the network alone, about a third of the size: enough to play
    venv.save(str(out / "vecnormalize.pkl"))
    venv.close()
    return out


def play(out_dir, stage, video=None, episodes=1, model_dir=None, seed=100, steps=EPISODE_STEPS):
    """Run the trained policy without exploration; returns per-episode summaries (and a video).
    Uses policy.zip if present, else actor.pt (what the repo ships in trained/)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    out = Path(out_dir)
    code = (out / "reward.py").read_text()
    Env = make_env_class()
    env = Env(code, stage, model_dir, visuals=video is not None)
    norm = VecNormalize.load(str(out / "vecnormalize.pkl"), DummyVecEnv([lambda: Env(code, stage, model_dir)]))
    norm.training = False
    if (out / "policy.zip").exists():
        policy = PPO.load(str(out / "policy.zip"), device="cpu")
    else:
        from stable_baselines3.common.policies import ActorCriticPolicy
        policy = ActorCriticPolicy.load(str(out / "actor.pt"), device="cpu")
    frames, summaries = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, pitch, front_only, fell, t = 0.0, [], 0, False, 0
        for t in range(steps):
            action, _ = policy.predict(norm.normalize_obs(obs[None]), deterministic=True)
            obs, r, fell, trunc, info = env.step(action[0])
            total += r
            s = state_from_data(env.model, env.data)
            pitch.append(s.trunk_pitch)
            front_only += (s.foot_contact["FR"] or s.foot_contact["FL"]) and not (
                s.foot_contact["RR"] or s.foot_contact["RL"])
            if video is not None and ep == 0 and t % 2 == 0:
                frames.append(env.render())
            if fell or trunc:
                break
        summaries.append({"return": round(total, 2), "steps": t + 1, "fell": bool(fell),
                          "max_pitch_deg": round(math.degrees(max(pitch)), 1),
                          "final_pitch_deg": round(math.degrees(pitch[-1]), 1),
                          "seconds_on_front_feet_only": round(front_only * CONTROL_DT, 2),
                          "forward_m": round(float(env.data.qpos[0] - env.q0[0]), 3)})
    env.close()
    if video is not None and frames:
        import imageio.v2 as imageio
        imageio.mimsave(str(video), frames, fps=int(1 / CONTROL_DT / 2), codec="libx264", quality=7,
                        macro_block_size=8)
    return summaries
