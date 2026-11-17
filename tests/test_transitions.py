"""Spec for worldmodel/data/transitions.py. Fails until you implement it."""

import json

import numpy as np
import pytest
import torch

from worldmodel.data import collect_episode, save_episode
from worldmodel.data.transitions import load_split_states, sample_windows


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    """A 3-episode, 20-step dataset in the real on-disk format (episodes + manifest)."""
    root = tmp_path_factory.mktemp("tiny")
    episodes, files = [], []
    for seed in [5, 6, 7]:
        ep = collect_episode(seed, num_steps=20)
        rel = f"train/ep_{seed:08d}.npz"
        save_episode(root / rel, ep)
        episodes.append(ep)
        files.append(rel)
    (root / "manifest.json").write_text(json.dumps({"splits": {"train": {"files": files}}}))
    return root, episodes


def encoded(n=4, t=30):
    """Fake split whose values encode their own position: state[e, t] = 1000*e + t, action[e, t] = same.

    Lets a test read off which episode and time step every sampled element came from.
    """
    code = 1000 * np.arange(n)[:, None] + np.arange(t + 1)[None, :]  # (n, t+1)
    states = torch.tensor(np.repeat(code[..., None], 8, axis=-1), dtype=torch.float32)
    actions = torch.tensor(code[:, :t], dtype=torch.int64)
    return states, actions


def test_load_split_states_shapes_dtypes_and_values(tiny_dataset):
    root, episodes = tiny_dataset
    states, actions = load_split_states(root, "train")
    assert states.shape == (3, 21, 8) and states.dtype == np.float32
    assert actions.shape == (3, 20) and actions.dtype == np.int64
    for i, ep in enumerate(episodes):  # manifest order
        np.testing.assert_array_equal(states[i], ep.states)
        np.testing.assert_array_equal(actions[i], ep.actions)


def test_sample_windows_shapes():
    states, actions = encoded()
    s, a = sample_windows(states, actions, length=5, batch_size=16, generator=torch.Generator().manual_seed(0))
    assert s.shape == (16, 6, 8) and a.shape == (16, 5)
    assert s.dtype == states.dtype and a.dtype == actions.dtype


def test_sample_windows_are_contiguous_and_aligned():
    """Each window is one episode, consecutive times, and action k sits between states k and k+1."""
    states, actions = encoded()
    s, a = sample_windows(states, actions, length=5, batch_size=200, generator=torch.Generator().manual_seed(0))
    code = s[..., 0].long()  # (B, 6): 1000*episode + time
    ep, t = code // 1000, code % 1000
    assert (ep == ep[:, :1]).all(), "a window mixes episodes"
    assert (t.diff(dim=1) == 1).all(), "window times are not consecutive"
    torch.testing.assert_close(a, code[:, :-1], msg="actions are not aligned with states[:, :-1]")


def test_sample_windows_covers_every_valid_start():
    """Uniform over ALL valid starts, including the first (0) and the last (T - length). Catches off-by-ones."""
    states, actions = encoded(n=2, t=10)
    s, _ = sample_windows(states, actions, length=4, batch_size=4000, generator=torch.Generator().manual_seed(0))
    starts = set((s[:, 0, 0].long() % 1000).tolist())
    assert starts == set(range(0, 10 - 4 + 1))
    episodes = set((s[:, 0, 0].long() // 1000).tolist())
    assert episodes == {0, 1}


def test_sample_windows_full_length_and_length_one():
    states, actions = encoded(n=2, t=10)
    g = torch.Generator().manual_seed(0)
    s, a = sample_windows(states, actions, length=10, batch_size=8, generator=g)  # only one valid start
    assert (s[:, 0, 0] % 1000 == 0).all() and s.shape == (8, 11, 8)
    s, a = sample_windows(states, actions, length=1, batch_size=8, generator=g)
    assert s.shape == (8, 2, 8) and a.shape == (8, 1)


def test_sample_windows_rejects_bad_lengths():
    states, actions = encoded(n=2, t=10)
    for bad in [0, 11]:
        with pytest.raises(ValueError):
            sample_windows(states, actions, length=bad, batch_size=4, generator=torch.Generator())


def test_sample_windows_reproducible_from_the_generator_seed():
    states, actions = encoded()
    s1, a1 = sample_windows(states, actions, 5, 32, torch.Generator().manual_seed(42))
    s2, a2 = sample_windows(states, actions, 5, 32, torch.Generator().manual_seed(42))
    torch.testing.assert_close(s1, s2)
    torch.testing.assert_close(a1, a2)
