"""Tests for worldmodel/data/tokens.py, and for `sample_windows` on token grids (step 5)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel.data.tokens import check_aligned, load_codebook, load_split_tokens
from worldmodel.data.transitions import load_split_states, sample_windows

SHA = "ab" * 32
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def token_dir(tmp_path):
    """A fake export: 3 episodes x 11 frames x 2x2 grid, codes < 16."""
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 16, size=(3, 11, 2, 2)).astype(np.uint16)
    np.save(tmp_path / "train.npy", tokens)
    manifest = {
        "tokenizer": {"sha256": SHA, "num_codes": 16, "grid": [2, 2]},
        "splits": {"train": {"file": "train.npy", "shape": list(tokens.shape), "dtype": "uint16"}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, tokens


def test_load_split_tokens_values_and_dtype(token_dir):
    root, tokens = token_dir
    out = load_split_tokens(root, "train")
    assert out.dtype == np.int64 and out.shape == tokens.shape
    np.testing.assert_array_equal(out, tokens)


def test_load_split_tokens_hash_check(token_dir):
    root, _ = token_dir
    load_split_tokens(root, "train", expected_sha256=SHA[:12])  # prefix is enough
    with pytest.raises(ValueError, match="tokenizer"):
        load_split_tokens(root, "train", expected_sha256="cd" * 6)


def test_load_split_tokens_unknown_split(token_dir):
    root, _ = token_dir
    with pytest.raises(ValueError, match="val"):
        load_split_tokens(root, "val")


def test_load_split_tokens_rejects_shape_mismatch_and_bad_codes(token_dir):
    root, tokens = token_dir
    np.save(root / "train.npy", tokens[:2])
    with pytest.raises(ValueError, match="shape"):
        load_split_tokens(root, "train")
    bad = tokens.copy()
    bad[0, 0, 0, 0] = 16
    np.save(root / "train.npy", bad)
    with pytest.raises(ValueError, match="num_codes"):
        load_split_tokens(root, "train")


def test_check_aligned():
    check_aligned(np.zeros((3, 11, 8, 8)), np.zeros((3, 10)))
    with pytest.raises(ValueError):
        check_aligned(np.zeros((3, 10, 8, 8)), np.zeros((3, 10)))  # tokens one frame short
    with pytest.raises(ValueError):
        check_aligned(np.zeros((4, 11, 8, 8)), np.zeros((3, 10)))  # different episode count


def test_load_codebook(tmp_path):
    weight = torch.randn(16, 4)
    torch.save({"config": {}, "model": {"quantizer.codebook.weight": weight, "other": torch.zeros(1)}},
               tmp_path / "model.pt")
    cb = load_codebook(tmp_path / "model.pt")
    assert cb.dtype == torch.float32 and cb.device.type == "cpu"
    torch.testing.assert_close(cb, weight)


# ---- sample_windows on token grids --------------------------------------------------------------


def encoded_tokens(n=4, t=30, grid=8):
    """Tokens whose every cell encodes (episode, time): 1000*e + t. Actions carry the same code."""
    code = 1000 * torch.arange(n)[:, None] + torch.arange(t + 1)[None, :]  # (n, t+1)
    tokens = code[:, :, None, None].expand(n, t + 1, grid, grid).contiguous()
    return tokens, code[:, :t].contiguous()


def test_sample_windows_on_tokens_shapes():
    tokens, actions = encoded_tokens()
    x, a = sample_windows(tokens, actions, length=5, batch_size=16, generator=torch.Generator().manual_seed(0))
    assert x.shape == (16, 6, 8, 8) and a.shape == (16, 5)
    assert x.dtype == torch.int64 and a.dtype == torch.int64


def test_sample_windows_on_tokens_contiguous_and_aligned():
    tokens, actions = encoded_tokens()
    x, a = sample_windows(tokens, actions, length=5, batch_size=200, generator=torch.Generator().manual_seed(0))
    # every cell of a frame comes from the same (episode, time)
    assert (x == x[..., :1, :1]).all()
    code = x[..., 0, 0]  # (B, 6)
    assert (code // 1000 == code[:, :1] // 1000).all()  # one episode per window
    assert (code[:, 1:] - code[:, :-1] == 1).all()  # consecutive frames
    assert torch.equal(a, code[:, :-1])  # action k is taken in frame k


# ---- the real export, if present ----------------------------------------------------------------


@pytest.mark.skipif(not (REPO / "data/v1_tokens/manifest.json").exists(), reason="token export not generated")
def test_real_tokens_align_with_states():
    tokens = load_split_tokens(REPO / "data/v1_tokens", "val", expected_sha256="172192c55925")
    states, actions = load_split_states(REPO / "data/v1", "val")
    check_aligned(tokens, actions)
    assert tokens.shape[2:] == (8, 8) and tokens.max() < 512
