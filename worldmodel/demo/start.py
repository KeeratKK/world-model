"""Real starting positions for the demo, drawn the way training windows are."""

from __future__ import annotations

import numpy as np

from worldmodel.env import HeldRandomPolicy, PhysicsConfig, PhysicsEnv

EPISODE_STEPS = 200  # length of a training episode
START_SEED_OFFSET = 100_000_000  # far above every dataset seed, so the demo never replays a training episode


def random_start(rng: np.random.Generator, num_frames: int = 8, cfg: PhysicsConfig = PhysicsConfig()):
    """num_frames consecutive frames from a random moment of a new random-play episode.

    Same start states, policy and hold lengths as the train split, and a uniformly random start time, as in
    window sampling. Returns (frames (C, 64, 64, 3) uint8, actions (C-1,) int64, env). env is the simulator
    standing at the last frame, so the comparison mode can carry on from exactly there.
    """
    
    seed = START_SEED_OFFSET + int(rng.integers(1_000_000))
    first = int(rng.integers(EPISODE_STEPS - num_frames + 1))
    env = PhysicsEnv(cfg, max_steps=EPISODE_STEPS)
    obs, _ = env.reset(seed=seed)
    policy = HeldRandomPolicy(np.random.default_rng([seed, 1]))  # as collect_episode
    frames, actions = [obs], []
    for _ in range(first + num_frames - 1):
        actions.append(policy())
        frames.append(env.step(actions[-1])[0])
    return np.stack(frames[first:]), np.array(actions[first:], dtype=np.int64), env
