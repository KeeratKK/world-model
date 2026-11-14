"""Tests for step 2: episode collection, storage and the split plan."""

import numpy as np
import pytest

from worldmodel.data import (
    DEFAULT_SPLITS,
    collect_episode,
    episode_seeds,
    load_episode,
    save_episode,
)
from worldmodel.data.stats import action_run_lengths, contact_onsets
from worldmodel.env import PhysicsConfig, State, render
from worldmodel.env.physics import NUM_ACTIONS

STEPS = 50


@pytest.fixture(scope="module")
def ep():
    return collect_episode(seed=7, num_steps=STEPS)


def test_shapes_and_dtypes(ep):
    assert ep.frames.shape == (STEPS + 1, 64, 64, 3) and ep.frames.dtype == np.uint8
    assert ep.actions.shape == (STEPS,) and ep.actions.dtype == np.int8
    assert ep.states.shape == (STEPS + 1, 8) and ep.states.dtype == np.float32
    assert ep.actions.min() >= 0 and ep.actions.max() < NUM_ACTIONS


def test_same_seed_same_episode(ep):
    again = collect_episode(seed=7, num_steps=STEPS)
    np.testing.assert_array_equal(ep.frames, again.frames)
    np.testing.assert_array_equal(ep.actions, again.actions)
    np.testing.assert_array_equal(ep.states, again.states)


def test_different_seed_different_episode(ep):
    other = collect_episode(seed=8, num_steps=STEPS)
    assert not np.array_equal(ep.states, other.states)


def test_policy_does_not_change_start_state():
    """Changing only the hold length must leave the starting state the same for a given seed."""
    a = collect_episode(seed=3, num_steps=5, hold_min=4, hold_max=12)
    b = collect_episode(seed=3, num_steps=5, hold_min=20, hold_max=40)
    np.testing.assert_array_equal(a.states[0], b.states[0])


def test_frames_match_states(ep):
    """Each frame must be the render of the state stored next to it (catches off-by-one alignment)."""
    cfg = PhysicsConfig()
    for t in [0, 1, STEPS // 2, STEPS]:
        s = ep.states[t].astype(np.float64)
        state = State(s[0:2], s[2:4], s[4:6], s[6:8])
        np.testing.assert_array_equal(render(state, cfg), ep.frames[t])


def test_actions_are_held():
    """Every run of one action lasts at least hold_min steps, except the last (cut off by the episode end)."""
    e = collect_episode(seed=11, num_steps=300, hold_min=4, hold_max=12)
    runs = action_run_lengths(e.actions)
    assert runs[:-1].min() >= 4


def test_save_load_roundtrip(ep, tmp_path):
    path = tmp_path / "split" / "ep.npz"
    save_episode(path, ep)
    loaded = load_episode(path)
    np.testing.assert_array_equal(loaded.frames, ep.frames)
    np.testing.assert_array_equal(loaded.actions, ep.actions)
    np.testing.assert_array_equal(loaded.states, ep.states)
    assert (loaded.seed, loaded.hold_min, loaded.hold_max) == (ep.seed, ep.hold_min, ep.hold_max)
    assert loaded.cfg == ep.cfg


def test_splits_have_disjoint_seeds():
    for base in [0, 123]:
        seen = set()
        for spec in DEFAULT_SPLITS.values():
            seeds = set(episode_seeds(base, spec))
            assert len(seeds) == spec.num_episodes
            assert not (seeds & seen), "two splits share an episode seed"
            seen |= seeds


def test_action_run_lengths():
    np.testing.assert_array_equal(action_run_lengths(np.array([1, 1, 1, 3, 3, 0])), [3, 2, 1])


def test_contact_onsets_finds_collisions():
    """Over a long episode the agent should hit the ball at least once."""
    e = collect_episode(seed=0, num_steps=400)
    assert len(contact_onsets(e)) > 0
