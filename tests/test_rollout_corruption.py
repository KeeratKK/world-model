"""Spec for worldmodel/training/rollout_corruption.py (the parallel transformer trained on its own rollouts)."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from worldmodel.models.parallel_transformer import ParallelTokenTransformer, imagine_parallel
from worldmodel.training.rollout_corruption import (
    rollout_corrupted_loss,
    rollout_train_step,
    rollout_windows,
    sample_num_generated,
)

K, B, C, M, G = 16, 6, 4, 4, 8
ALL_M = torch.tensor([0, 1, 2, 3, 4, 0])


def make(dropout=0.0, seed=0):
    """Weights 10x the 0.02 init, so different inputs give clearly different predictions."""
    torch.manual_seed(seed)
    m = ParallelTokenTransformer(torch.randn(K, 4), d_model=32, n_layers=2, n_heads=4, dropout=dropout, max_frames=C)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(10)
    return m.eval()


def data(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, C + M + 1, G, G), generator=g), torch.randint(5, (B, C + M), generator=g)


class Spy(nn.Module):
    """Wraps a model and records (inputs, actions, grad enabled, training mode) of every call."""

    def __init__(self, model):
        super().__init__()
        self.inner, self.max_frames, self.num_codes, self.calls = model, model.max_frames, model.num_codes, []

    def forward(self, tokens, actions):
        self.calls.append((tokens.clone(), actions.clone(), torch.is_grad_enabled(), self.inner.training))
        return self.inner(tokens, actions)


def expected_window(model, tokens, actions, b, m):
    """Window b on its own, straight from the definition."""
    seq = tokens[b : b + 1, :C]
    if m > 0:
        seq = torch.cat([seq, imagine_parallel(model, seq, actions[b : b + 1, : C - 1 + m])], dim=1)
    return seq[0, m : m + C]


# ---- m -------------------------------------------------------------------------------------------


def test_m_follows_the_documented_draws():
    m = sample_num_generated(1000, 8, 0.5, 0.25, torch.Generator().manual_seed(3))
    g = torch.Generator().manual_seed(3)
    u, partial = torch.rand(1000, generator=g), torch.randint(1, 8, (1000,), generator=g)
    want = [0 if x < 0.5 else 8 if x >= 0.75 else p for x, p in zip(u.tolist(), partial.tolist())]
    assert m.dtype == torch.int64 and m.shape == (1000,) and m.tolist() == want


def test_m_shares():
    m = sample_num_generated(40000, 8, 0.5, 0.25, torch.Generator().manual_seed(0))
    share = torch.bincount(m, minlength=9) / len(m)
    assert abs(share[0] - 0.5) < 0.01 and abs(share[8] - 0.25) < 0.01
    assert ((share[1:8] - 0.25 / 7).abs() < 0.005).all()


# ---- the windows ---------------------------------------------------------------------------------


def test_windows_match_the_definition():
    model, (tokens, actions) = make(), data()
    before = tokens.clone()
    x = rollout_windows(model, tokens, actions, ALL_M)
    assert x.shape == (B, C, G, G) and x.dtype == torch.int64
    for b, m in enumerate(ALL_M.tolist()):
        assert torch.equal(x[b], expected_window(model, tokens, actions, b, m)), f"m = {m}"
    assert torch.equal(tokens, before), "tokens was modified"
    assert not torch.equal(x[4], tokens[4, M : M + C]), "the m = 4 window should hold generated frames"


def test_generation_does_no_unneeded_work():
    model, (tokens, actions) = Spy(make()), data()
    m = torch.tensor([0, 2, 0, 1, 0, 0])
    rollout_windows(model, tokens, actions, m)
    assert len(model.calls) == 2, "max(m) = 2 steps"
    assert all(len(c[0]) == 2 for c in model.calls), "only the two windows with m > 0"
    model.calls.clear()
    x = rollout_windows(model, tokens, actions, torch.zeros(B, dtype=torch.long))
    assert not model.calls and torch.equal(x, tokens[:, :C])


@pytest.mark.parametrize("training", [True, False])
def test_generation_mode(training):
    inner = make(dropout=0.5)
    model, (tokens, actions) = Spy(inner), data()
    model.train(training)
    x = rollout_windows(model, tokens, actions, ALL_M)
    assert all(not grad and not was_training for _, _, grad, was_training in model.calls)
    assert model.training == training and inner.training == training, "the mode must be restored"
    inner.eval()
    assert torch.equal(x[4], expected_window(inner, tokens, actions, 4, 4))


# ---- the loss ------------------------------------------------------------------------------------


@pytest.mark.parametrize("corrupt", [True, False])
def test_loss_inputs_actions_and_targets(corrupt):
    model, (tokens, actions) = Spy(make()), data()
    loss, logits = rollout_corrupted_loss(model, tokens, actions, ALL_M, corrupt_inputs=corrupt)
    assert logits.shape == (B, C, G, G, K) and loss.dim() == 0
    x, a, grad, _ = model.calls[-1]
    assert grad and len(model.calls) == (M + 1 if corrupt else 1)
    ce = []
    for b, m in enumerate(ALL_M.tolist()):
        want = expected_window(model.inner, tokens, actions, b, m) if corrupt else tokens[b, m : m + C]
        assert torch.equal(x[b], want), f"m = {m}: wrong input frames"
        assert torch.equal(a[b], actions[b, m : m + C]), f"m = {m}: wrong actions"
        ce.append(nn.functional.cross_entropy(logits[b].reshape(-1, K), tokens[b, m + 1 : m + C + 1].reshape(-1)))
    torch.testing.assert_close(loss, torch.stack(ce).mean())


def test_all_m_zero_is_plain_teacher_forcing():
    from worldmodel.training.token_losses import loss_fn

    model, (tokens, actions) = make(), data()
    zero = torch.zeros(B, dtype=torch.long)
    want, _ = loss_fn(model, tokens[:, : C + 1], actions[:, :C])
    for corrupt in (True, False):
        torch.testing.assert_close(rollout_corrupted_loss(model, tokens, actions, zero, corrupt)[0], want)


def test_final_pass_keeps_training_mode():
    model, (tokens, actions) = Spy(make(dropout=0.5)), data()
    model.train()
    loss, _ = rollout_corrupted_loss(model, tokens, actions, ALL_M)
    assert model.calls[-1][3], "the pass with gradients must use dropout"
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_train_step_updates_the_model():
    model, (tokens, actions) = make(), data()
    before = [p.clone() for p in model.parameters()]
    loss = rollout_train_step(model, torch.optim.AdamW(model.parameters(), lr=1e-3), tokens, actions, ALL_M)
    assert isinstance(loss, float) and any(not torch.equal(p, q) for p, q in zip(model.parameters(), before))


# ---- configs -------------------------------------------------------------------------------------


def test_configs_are_twins():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_token_model", root / "scripts/train_token_model.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    run, control = (script.load_config(script.TokenTrainConfig, root / f"configs/token_transformer_parallel_{n}.yaml", [])
                    for n in ("rollout", "rollout_control"))
    for cfg in (run, control):
        script.check_transformer_config(cfg)
    assert {k for k in vars(run) if getattr(run, k) != getattr(control, k)} == {"name", "rollout_depth_control"}
    run.model = "transformer"
    run.max_frames = 9
    with pytest.raises(ValueError):
        script.check_transformer_config(run)
