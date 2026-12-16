"""Spec for validate() in scripts/train_token_model.py, plus tests of its val-window plumbing.

The trick: toy data whose next frame is a known function of the current one (rows 0-1 of every
frame increment by 1, the rest stay put). Fake models that predict 'copy', 'increment', or
'copy early, increment late' then have accuracies and losses we can work out in advance.
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch import nn

_spec = importlib.util.spec_from_file_location(
    "train_token_model", Path(__file__).parents[1] / "scripts" / "train_token_model.py"
)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

K, W, L, WARMUP, SCALE = 12, 7, 6, 2, 20.0


def toy_val(seed=0):
    g = torch.Generator().manual_seed(seed)
    first = torch.randint(K, (W, 8, 8), generator=g)
    frames = [first]
    for _ in range(L):
        nxt = frames[-1].clone()
        nxt[:, :2] = (nxt[:, :2] + 1) % K  # rows 0-1 change, rows 2-7 don't
        frames.append(nxt)
    tokens = torch.stack(frames, dim=1)  # (W, L+1, 8, 8)
    obj = torch.zeros(W, L, 8, 8, dtype=torch.bool)
    obj[..., 0, :2] = True  # 2 object cells per frame, both changing
    obj[..., 5, :1] = True  # 1 object cell per frame, not changing
    return {"tokens": tokens, "actions": torch.randint(5, (W, L), generator=g), "object": obj}


class Fake(nn.Module):
    """Predicts with confidence SCALE: 'copy' (next = current), 'plus' (the true rule), 'late'
    (copy for positions t < WARMUP, the true rule after) or 'later' (copy for t <= WARMUP)."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, tokens, a, h=None):
        plus = tokens.clone()
        plus[..., :2, :] = (plus[..., :2, :] + 1) % K
        if self.kind == "copy":
            pred = tokens
        elif self.kind == "plus":
            pred = plus
        else:
            t = torch.arange(tokens.shape[1])[None, :, None, None]
            first_plus = WARMUP if self.kind == "late" else WARMUP + 1
            pred = torch.where(t < first_plus, tokens, plus)
        return nn.functional.one_hot(pred, K).float() * SCALE + self.dummy * 0, None


# per-cell cross-entropy of a SCALE-confident one-hot prediction, right or wrong
CE_RIGHT = math.log(1 + (K - 1) * math.exp(-SCALE))
CE_WRONG = SCALE + CE_RIGHT


def test_perfect_model():
    out = script.validate(Fake("plus"), toy_val(), chunk=3, warmup=WARMUP)
    assert set(out) == {"val_loss", "acc_all", "acc_object", "acc_changed", "acc_changed_late"}
    assert all(type(v) is float for v in out.values()), "plain floats for the CSV logger"
    assert out["val_loss"] == pytest.approx(CE_RIGHT, abs=1e-6)
    assert out["acc_all"] == out["acc_object"] == out["acc_changed"] == out["acc_changed_late"] == 1.0


def test_copy_model_matches_the_copy_baseline():
    val = toy_val()
    out = script.validate(Fake("copy"), val, chunk=3, warmup=WARMUP)
    assert out["acc_all"] == pytest.approx(48 / 64)
    assert out["acc_object"] == pytest.approx(1 / 3)
    assert out["acc_changed"] == 0.0 and out["acc_changed_late"] == 0.0
    assert out["val_loss"] == pytest.approx((48 * CE_RIGHT + 16 * CE_WRONG) / 64, rel=1e-6)
    base = script.copy_baseline(val)
    for k in ("acc_all", "acc_object", "acc_changed"):
        assert out[k] == pytest.approx(base[k])


def test_late_accuracy_excludes_warmup_positions():
    out = script.validate(Fake("late"), toy_val(), chunk=3, warmup=WARMUP)
    assert out["acc_changed_late"] == 1.0
    assert out["acc_changed"] == pytest.approx((L - WARMUP) / L)


def test_position_warmup_itself_counts_as_late():
    """'later' is wrong at t = WARMUP: late accuracy is (L - WARMUP - 1) / (L - WARMUP), not 1."""
    out = script.validate(Fake("later"), toy_val(), chunk=3, warmup=WARMUP)
    assert out["acc_changed_late"] == pytest.approx((L - WARMUP - 1) / (L - WARMUP))


@pytest.mark.parametrize("kind", ["copy", "late"])
def test_result_does_not_depend_on_chunk_size(kind):
    """W = 7 windows: chunk 3 leaves a last chunk of 1, so an unweighted mean of chunk means drifts.
    The first 4 windows are made static, so chunks really differ in loss."""
    val = toy_val()
    val["tokens"][:4] = val["tokens"][:4, :1].clone()
    ref = script.validate(Fake(kind), val, chunk=W, warmup=WARMUP)
    for chunk in (1, 3, 4):
        out = script.validate(Fake(kind), val, chunk=chunk, warmup=WARMUP)
        for k in ref:
            assert out[k] == pytest.approx(ref[k], rel=1e-6), f"{k} with chunk={chunk}"


def test_sets_eval_mode():
    model = Fake("plus")
    model.train()
    script.validate(model, toy_val(), chunk=3, warmup=WARMUP)
    assert not model.training


# ---- plumbing: make_val_windows ------------------------------------------------------------------


def test_make_val_windows_alignment():
    E, T, window = 3, 20, 6  # 3 windows per episode, the last 2 transitions unused
    code = 1000 * torch.arange(E)[:, None] + torch.arange(T + 1)[None, :]  # (E, T+1): episode, time
    tokens = code[:, :, None, None].expand(E, T + 1, 8, 8).contiguous()
    obj = (code % 2 == 0)[:, :, None, None].expand(E, T + 1, 8, 8).contiguous()
    val = script.make_val_windows(tokens, code[:, :T].contiguous(), obj, window)
    assert val["tokens"].shape == (E * 3, window + 1, 8, 8)
    assert val["actions"].shape == (E * 3, window) and val["object"].shape == (E * 3, window, 8, 8)
    c = val["tokens"][..., 0, 0]  # (W, window+1)
    assert (c[:, 1:] - c[:, :-1] == 1).all() and (c // 1000 == c[:, :1] // 1000).all()
    assert sorted((c[:, 0] % 1000).tolist()) == [0, 0, 0, 6, 6, 6, 12, 12, 12]
    assert torch.equal(val["actions"], c[:, :-1])
    assert torch.equal(val["object"][..., 0, 0], c[:, 1:] % 2 == 0)  # masks of the TARGET frames
