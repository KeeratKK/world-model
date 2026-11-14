"""Gymnasium wrapper: observations are rendered frames and `info` holds the true state."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from worldmodel.env import physics
from worldmodel.env.physics import NUM_ACTIONS, PhysicsConfig, random_state
from worldmodel.env.render import render


class PhysicsEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: PhysicsConfig = PhysicsConfig(), image_size: int = 64, max_steps: int = 200):
        self.cfg = cfg
        self.image_size = image_size
        self.max_steps = max_steps
        self.observation_space = spaces.Box(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.state: physics.State | None = None
        self.t = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.state = random_state(self.np_random, self.cfg)
        self.t = 0
        return self.render(), self._info()

    def step(self, action):
        self.state = physics.step(self.state, int(action), self.cfg)
        self.t += 1
        truncated = self.t >= self.max_steps

        # obs, reward, terminated, truncated, information
        return self.render(), 0.0, False, truncated, self._info()

    def render(self) -> np.ndarray:
        return render(self.state, self.cfg, self.image_size)

    def _info(self) -> dict:
        return {"state": self.state.as_vector(), "t": self.t}
