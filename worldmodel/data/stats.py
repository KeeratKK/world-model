"""Summary statistics for episodes, used to inspect a dataset and to catch data bugs."""

from __future__ import annotations

import numpy as np

from worldmodel.data.episodes import Episode
from worldmodel.env.physics import NUM_ACTIONS, PhysicsConfig

# Slack (px) added to the radius sum when deciding that the agent and ball are touching.
CONTACT_SLACK = 0.5


def contact_mask_from_states(states: np.ndarray, cfg: PhysicsConfig) -> np.ndarray:
    """(...,) bool from (..., 8) states: True where the agent and the ball are touching.

    Works on one episode (T+1, 8) or a batch (N, T+1, 8); `...` means "any leading dimensions".
    """
    
    dist = np.linalg.norm(states[..., 0:2] - states[..., 4:6], axis=-1)
    return dist < cfg.agent_radius + cfg.ball_radius + CONTACT_SLACK


def contact_mask(ep: Episode) -> np.ndarray:
    """(T+1,) bool: True on frames where the agent and the ball are touching."""

    return contact_mask_from_states(ep.states, ep.cfg)


def contact_onsets(ep: Episode) -> np.ndarray:
    """Frame indices where a new agent-ball contact starts. We reuse this later for collision timing."""

    c = contact_mask(ep)
    return np.flatnonzero(c[1:] & ~c[:-1]) + 1


def action_run_lengths(actions: np.ndarray) -> np.ndarray:
    """Lengths of runs of the same action, e.g. [1,1,1,3,3] -> [3, 2] (3 represents run of 1's and 2 is the run of 3's)."""

    change = np.flatnonzero(np.diff(actions)) + 1
    bounds = np.concatenate([[0], change, [len(actions)]])
    return np.diff(bounds)


def episode_stats(ep: Episode) -> dict:
    """Organize all the statistics of an episode and returns a dict"""
    
    s, cfg = ep.states, ep.cfg
    ball_speed = np.linalg.norm(s[:, 6:8], axis=1)
    agent_speed = np.linalg.norm(s[:, 2:4], axis=1)
    ball_resting = (s[:, 5] > cfg.arena_size - cfg.ball_radius - 0.5) & (ball_speed < 0.3)

    return {
        "action_counts": np.bincount(ep.actions, minlength=NUM_ACTIONS),
        "mean_action_run": float(action_run_lengths(ep.actions).mean()),
        "contacts": len(contact_onsets(ep)),
        "mean_ball_speed": float(ball_speed.mean()),
        "mean_agent_speed": float(agent_speed.mean()),
        "ball_resting_frac": float(ball_resting.mean()),
        "pos_min": float(s[:, [0, 1, 4, 5]].min()),
        "pos_max": float(s[:, [0, 1, 4, 5]].max()),
    }
