"""Step 1: 2D physics environment (Gymnasium-style API, NumPy physics + rendering)."""

from worldmodel.env.env import PhysicsEnv
from worldmodel.env.physics import PhysicsConfig, State
from worldmodel.env.policies import HeldRandomPolicy
from worldmodel.env.render import render

__all__ = ["PhysicsEnv", "PhysicsConfig", "State", "HeldRandomPolicy", "render"]
