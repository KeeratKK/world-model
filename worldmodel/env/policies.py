"""Policies for collecting data."""

from __future__ import annotations

import numpy as np

from worldmodel.env.physics import NUM_ACTIONS


class HeldRandomPolicy:
    """Random actions, each held for a random number of steps.

    Picking a new random action every step makes the agent jitter in place. Holding each action for
    a while produces real trajectories, which gives the world model more interesting dynamics to learn.
    """

    def __init__(self, rng: np.random.Generator, hold_min: int = 4, hold_max: int = 12):
        self.rng = rng
        self.hold_min = hold_min
        self.hold_max = hold_max
        self.action = 0
        self.steps_left = 0

    def __call__(self) -> int:
        if self.steps_left == 0:
            self.action = int(self.rng.integers(NUM_ACTIONS))
            self.steps_left = int(self.rng.integers(self.hold_min, self.hold_max + 1))
        self.steps_left -= 1
        return self.action
