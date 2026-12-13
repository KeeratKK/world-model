"""Spec for worldmodel/data/frames.py. Fails until you implement it."""

import json

import numpy as np
import pytest
import torch

from worldmodel.data import collect_episode, save_episode
from worldmodel.data.frames import frames_to_float, load_split_frames, sample_frames
from worldmodel.data.transitions import load_split_states
from worldmodel.env.physics import State
from worldmodel.env.render import render


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    """A 3-episode, 20-step dataset in the real on-disk format (episodes + manifest)."""
    root = tmp_path_factory.mktemp("tiny_frames")
    episodes, files = [], []
    for seed in [5, 6, 7]:
        ep = collect_episode(seed, num_steps=20)
        rel = f"train/ep_{seed:08d}.npz"
        save_episode(root / rel, ep)
        episodes.append(ep)
        files.append(rel)
    (root / "manifest.json").write_text(json.dumps({"splits": {"train": {"files": files}}}))
    return root, episodes


def encoded_frames(m=50, size=8):
    """Fake split where frame i is filled with the value i, so a sampled frame reveals its index."""
    values = torch.arange(m, dtype=torch.uint8)
    return values[:, None, None, None].expand(m, 3, size, size).contiguous()


def frame_ids(batch):
    """Recover the index of each sampled frame from `encoded_frames`, after float conversion."""
    return (batch[:, 0, 0, 0] * 255).round().long()


# --- load_split_frames ---


def test_load_shapes_and_dtype(tiny_dataset):
    root, _ = tiny_dataset
    frames = load_split_frames(root, "train")
    assert frames.shape == (3 * 21, 3, 64, 64), "expected (N*(T+1), 3, H, W), channels-first"
    assert frames.dtype == np.uint8, "frames must stay uint8 (D21)"


def test_load_values_are_episode_major_in_manifest_order(tiny_dataset):
    root, episodes = tiny_dataset
    frames = load_split_frames(root, "train")
    for i, ep in enumerate(episodes):
        expected = ep.frames.transpose(0, 3, 1, 2)  # (T+1, H, W, 3) -> (T+1, 3, H, W)
        np.testing.assert_array_equal(frames[i * 21 : (i + 1) * 21], expected)


def test_load_rows_align_with_flattened_states(tiny_dataset):
    """Row i of the frames and of the flattened states are the same moment (the probe needs this).

    Checked by re-rendering every flattened state and comparing it with the loaded frame. An
    off-by-one shift fails this; a looser check (agent colour at the agent's position) did not,
    because the agent moves less than its radius per step.
    """
    root, episodes = tiny_dataset
    frames = load_split_frames(root, "train")
    states = load_split_states(root, "train")[0].reshape(-1, 8)
    assert len(frames) == len(states)
    cfg = episodes[0].cfg
    for i, s in enumerate(states):
        state = State(s[0:2].copy(), s[2:4].copy(), s[4:6].copy(), s[6:8].copy())
        rendered = render(state, cfg).transpose(2, 0, 1)
        # float32 storage can move one edge pixel (PROGRESS, 2026-11-13), so allow a few.
        mismatched = (rendered != frames[i]).any(axis=0).sum()
        assert mismatched <= 2, f"row {i}: frame and state differ in {mismatched} pixels"


# --- frames_to_float ---


def test_to_float_range_dtype_and_shape():
    x = torch.tensor([0, 128, 255], dtype=torch.uint8).reshape(1, 3, 1, 1)
    y = frames_to_float(x)
    assert y.dtype == torch.float32 and y.shape == x.shape
    torch.testing.assert_close(y.flatten(), torch.tensor([0.0, 128 / 255, 1.0]))


def test_to_float_rejects_non_uint8():
    """Calling it twice (or on already-float data) must fail loudly."""
    with pytest.raises(TypeError):
        frames_to_float(torch.rand(2, 3, 4, 4))
    with pytest.raises(TypeError):
        frames_to_float(frames_to_float(torch.zeros(1, 3, 2, 2, dtype=torch.uint8)))


# --- sample_frames ---


def test_sample_shape_dtype_range_and_device():
    frames = encoded_frames()
    batch = sample_frames(frames, batch_size=16, generator=torch.Generator().manual_seed(0))
    assert batch.shape == (16, 3, 8, 8)
    assert batch.dtype == torch.float32
    assert batch.device == frames.device
    assert 0.0 <= batch.min() and batch.max() <= 1.0


def test_sample_returns_whole_real_frames():
    """Each sampled image is one stored frame, not a mix of several."""
    frames = encoded_frames()
    batch = sample_frames(frames, batch_size=64, generator=torch.Generator().manual_seed(0))
    ids = frame_ids(batch)
    expected = frames_to_float(frames[ids])
    torch.testing.assert_close(batch, expected)


def test_sample_covers_every_frame_including_first_and_last():
    frames = encoded_frames(m=50)
    batch = sample_frames(frames, batch_size=5000, generator=torch.Generator().manual_seed(0))
    assert set(frame_ids(batch).tolist()) == set(range(50))


def test_sample_reproducible_from_the_generator_seed():
    frames = encoded_frames()
    b1 = sample_frames(frames, 32, torch.Generator().manual_seed(42))
    b2 = sample_frames(frames, 32, torch.Generator().manual_seed(42))
    torch.testing.assert_close(b1, b2)
