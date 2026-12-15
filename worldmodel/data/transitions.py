"""State-only data for step 3: whole splits as arrays, and random training windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from worldmodel.data.episodes import split_paths


def load_split_states(root: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `states` (N, T+1, 8) float32 and `actions` (N, T) int64 for every episode in a split.

    Episodes in manifest order. Alignment (D10): actions[:, t] is taken in states[:, t] and
    produces states[:, t+1].

    Load ONLY the states and actions, not the frames: the train split's frames are about 2.5 GB
    uncompressed, and step 3 never looks at them.
    """

    paths = split_paths(root, split)

    states, actions = [], []

    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            states.append(z["states"])
            actions.append(z["actions"])

    return np.stack(states, dtype=np.float32), np.stack(actions, dtype=np.int64)


def sample_windows(
    states: torch.Tensor,
    actions: torch.Tensor,
    length: int,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random training windows of `length` steps.

    states (N, T+1, 8) and actions (N, T) are whole splits as tensors (possibly on the GPU).
    Returns states (B, length+1, 8) and actions (B, length) on the same device. A window holds
    length+1 states because `length` actions each need a state before and after.

    Only the first two axes are indexed, so `states` can be any (N, T+1, ...) tensor: step 5 passes
    token grids (N, T+1, 8, 8) and gets (B, length+1, 8, 8) back (tests/test_tokens.py).

    - Episode and start time are uniform over all valid choices: every start from 0 up to the last
      one where the window still fits.
    - `length=1` gives single transitions (for the MLP); longer windows are sequences (for the GRU).
    - Draw the random indices on the CPU with `generator` (so sampling depends only on the seed,
      whatever the device), then move them to the data's device.
    - Raise ValueError unless 1 <= length <= T.
    """

    N, T = actions.shape

    if not 1 <= length <= T:
        raise ValueError(f"Length is not between 1 and {T}, got {length}")

    episode_indices = torch.randint(high=N, size=(batch_size, 1), generator=generator)
    start_times = torch.randint(high=T - length + 1, size=(batch_size, 1), generator=generator)

    time_indices = start_times + torch.arange(length + 1)

    episode_indices = episode_indices.to(states.device)
    time_indices = time_indices.to(states.device)

    state_batch = states[episode_indices, time_indices, :]
    action_batch = actions[episode_indices, time_indices[:, :-1]]

    return state_batch, action_batch

