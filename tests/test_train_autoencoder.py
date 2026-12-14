"""Spec for validate() in scripts/train_autoencoder.py. Fails until you implement it.

The trick (same as test_train_state_model.py): fake models whose outputs we know in advance.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from worldmodel.data import collect_episode
from worldmodel.eval.recon import PALETTE, object_metrics
from worldmodel.models.autoencoder import preprocess, to_image
from worldmodel.training.tokenizer_losses import reconstruction_loss

# scripts/ is not a package, so load the script as a module by its path.
_spec = importlib.util.spec_from_file_location(
    "train_autoencoder", Path(__file__).parents[1] / "scripts" / "train_autoencoder.py"
)
train_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_script)

KEYS = {"val_loss"} | {f"{o}_{m}" for o in ["agent", "ball"] for m in ["iou", "pos_err_px", "missing"]}


class Perfect(nn.Module):
    """Reconstructs every frame exactly. Records whether gradients were on and its mode."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, x):
        self.calls.append((len(x), torch.is_grad_enabled(), self.training))
        return preprocess(x) + 0 * self.unused


class Shifted(nn.Module):
    """Reconstructs every frame moved 2 px down (wrapping), plus a small brightness offset."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return preprocess(x).roll(2, dims=2) + 0.1 + 0 * self.unused


@pytest.fixture(scope="module")
def val_x():
    """13 real frames: an odd count, so chunks of 5 come out unequal (5, 5, 3)."""
    ep = collect_episode(seed=7, num_steps=120)
    frames = ep.frames[::9][:13].transpose(0, 3, 1, 2)
    return torch.tensor(frames.copy(), dtype=torch.float32) / 255


def test_perfect_model_scores_perfectly(val_x):
    m = train_script.validate(Perfect(), val_x, batch_size=5)
    assert set(m) == KEYS and all(isinstance(v, float) for v in m.values())
    assert m["val_loss"] == pytest.approx(0.0, abs=1e-10)
    for o in ["agent", "ball"]:
        assert m[f"{o}_iou"] == pytest.approx(1.0)
        assert m[f"{o}_pos_err_px"] == pytest.approx(0.0)
        assert m[f"{o}_missing"] == pytest.approx(0.0)


def test_runs_without_gradients_in_eval_mode_and_in_chunks(val_x):
    model = Perfect()
    train_script.validate(model, val_x, batch_size=5)
    assert [n for n, _, _ in model.calls] == [5, 5, 3], "expected chunks of batch_size"
    assert not any(grad for _, grad, _ in model.calls), "validate should run under no_grad"
    assert not any(training for _, _, training in model.calls), "validate should use eval mode"


def test_matches_a_whole_set_computation_for_any_chunk_size(val_x):
    """Unequal chunks must not bias the result: compare against one big un-chunked computation."""
    model = Shifted()
    with torch.no_grad():
        out = model(val_x)
    expected = {"val_loss": reconstruction_loss(out, val_x).item(), **object_metrics(to_image(out), val_x)}
    for bs in [1, 5, 13, 100]:
        got = train_script.validate(model, val_x, batch_size=bs)
        for k in KEYS:
            assert got[k] == pytest.approx(expected[k], rel=1e-5, abs=1e-6), f"{k} with batch_size={bs}"


def test_a_blank_reconstruction_loses_both_objects(val_x):
    class Blank(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return preprocess(PALETTE[0]).view(1, 3, 1, 1).expand_as(x) + 0 * self.unused

    m = train_script.validate(Blank(), val_x, batch_size=5)
    assert m["agent_missing"] == pytest.approx(1.0) and m["ball_missing"] == pytest.approx(1.0)
    assert m["agent_iou"] == pytest.approx(0.0) and m["ball_iou"] == pytest.approx(0.0)
    assert m["val_loss"] > 0
