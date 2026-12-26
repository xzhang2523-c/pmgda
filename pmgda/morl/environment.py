"""Two vector-reward tasks adapted from LibMOON's PG-MORL migration.

Original environments: mit-gfx/PGMORL, commit 71fd9ac1128ca129de4a7c8725d5f650e329379f.
MIT copyright 2020 MIT Graphics Group. See LICENSE.pgmorl.
"""

import hashlib
from pathlib import Path
from typing import ClassVar

import numpy as np

# XML file, observation dimension, action dimension.
TASKS = {"MO-Ant-v2": ("ant", 27, 8), "MO-HalfCheetah-v2": ("half_cheetah", 17, 6)}
ASSETS = Path(__file__).parent / "assets"
HORIZON = 500


def environment_contract(name):
    """Identify the exact MuJoCo model without importing the simulator."""
    asset, obs_dim, action_dim = TASKS[name]
    return {
        "identity": f"libmoon.pgmorl_mujoco3.{name}.v1",
        "observation_dimension": obs_dim,
        "action_dimension": action_dim,
        "max_episode_steps": HORIZON,
        "xml_sha256": hashlib.sha256((ASSETS / f"{asset}.xml").read_bytes()).hexdigest(),
    }


def make_pgmorl(name):
    """Build the deterministic-reset PG-MORL variant, with two raw rewards."""
    from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
    from gymnasium.spaces import Box
    from gymnasium.wrappers import TimeLimit

    asset, obs_dim, action_dim = TASKS[name]
    ant = asset == "ant"
    contract = environment_contract(name)

    class VectorEnv(MujocoEnv):
        metadata: ClassVar[dict] = {"render_modes": ["human", "rgb_array", "depth_array"]}

        def __init__(self):
            self.reward_dim = self.obj_dim = 2
            self.reward_space = Box(-np.inf, np.inf, shape=(2,), dtype=np.float64)
            super().__init__(
                str(ASSETS / f"{asset}.xml"),
                5,
                observation_space=Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float64),
                render_mode=None,
            )
            if self.action_space.shape != (action_dim,):
                raise ValueError("Unexpected actuator count in task XML")

        def _get_obs(self):
            start = 2 if ant else 1
            return np.concatenate([self.data.qpos[start:], self.data.qvel]).copy()

        def reset_model(self):
            self.set_state(self.init_qpos, self.init_qvel)
            return self._get_obs()

        def step(self, action):
            action = np.asarray(action, dtype=np.float64)
            if action.shape != (action_dim,) or not np.isfinite(action).all():
                raise ValueError(f"Expected {action_dim} finite action components")
            applied = np.clip(action, -1.0, 1.0)
            before = self.get_body_com("torso")[:2].copy() if ant else self.data.qpos[0]
            self.do_simulation(applied, self.frame_skip)
            cost = np.square(applied).sum()
            if ant:
                velocity = (self.get_body_com("torso")[:2] - before) / self.dt
                reward = velocity + (1.0 - 0.5 * cost)
                terminated = not np.isfinite(self.state_vector()).all()
                scalar = float(reward.mean())
            else:
                velocity = (self.data.qpos[0] - before) / self.dt
                reward = np.array([min(4.0, velocity) + 1.0, 4.0 - cost + 1.0])
                terminated = not (abs(self.data.qpos[2]) < np.deg2rad(50))
                scalar = 0.0
            info = {
                "obj": reward.copy(),
                "scalar_reward": scalar,
                "applied_action": applied,
                "environment_identity": contract["identity"],
            }
            return self._get_obs(), reward, bool(terminated), False, info

    return TimeLimit(VectorEnv(), max_episode_steps=HORIZON)
