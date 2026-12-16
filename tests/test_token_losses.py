"""Spec for worldmodel/training/token_losses.py. Fails until you implement it.

The loss tests use a fake model whose logits are fixed and known, so they check YOUR loss logic
(inputs, targets, the K-last layout) independently of TokenGRU.
"""

import math

import pytest
import torch
from torch import nn

from worldmodel.models.token_dynamics import TokenGRU
from worldmodel.training.token_losses import loss_fn, train_step

B, L, K = 3, 5, 7


class FakeModel(nn.Module):
    """Returns fixed random logits (a parameter, so it can be trained) and records its inputs."""

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.logits = nn.Parameter(torch.randn(B, L, 8, 8, K, generator=g))
        self.calls = []

    def forward(self, tokens, a, h=None):
        self.calls.append((tokens.clone(), a.clone(), h))
        return self.logits * 1.0, torch.zeros(1)


def window(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, L + 1, 8, 8), generator=g), torch.randint(5, (B, L), generator=g)


def reference_ce(logits, targets):
    """Per-cell negative log-likelihood, K on the last axis, no reshapes: -log p[target], averaged."""
    logp = torch.log_softmax(logits, dim=-1)
    return -logp.gather(-1, targets[..., None]).squeeze(-1).mean()


def test_model_gets_current_frames_all_actions_and_no_state():
    model = FakeModel()
    tokens, actions = window()
    loss_fn(model, tokens, actions)
    assert len(model.calls) == 1, "one call over the whole window"
    x, a, h = model.calls[0]
    assert torch.equal(x, tokens[:, :-1]) and torch.equal(a, actions) and h is None


def test_loss_is_per_cell_cross_entropy_against_the_next_frame():
    model = FakeModel()
    tokens, actions = window()
    loss, logits = loss_fn(model, tokens, actions)
    assert loss.dim() == 0
    torch.testing.assert_close(loss, reference_ce(model.logits.detach(), tokens[:, 1:]))
    assert logits.shape == (B, L, 8, 8, K)
    torch.testing.assert_close(logits, model.logits.detach(), check_layout=False)


def test_targets_are_the_next_frame_not_the_current_one():
    """Logits that put all mass on the NEXT frame's tokens give ~0 loss."""
    tokens, actions = window()
    model = FakeModel()
    with torch.no_grad():
        model.logits.copy_(nn.functional.one_hot(tokens[:, 1:], K).float() * 50)
    loss, _ = loss_fn(model, tokens, actions)
    assert loss.item() < 1e-6


def test_uniform_logits_give_log_k():
    model = FakeModel()
    with torch.no_grad():
        model.logits.zero_()
    loss, _ = loss_fn(model, *window())
    assert loss.item() == pytest.approx(math.log(K), rel=1e-6)


def test_loss_has_gradients():
    model = FakeModel()
    loss, _ = loss_fn(model, *window())
    loss.backward()
    assert model.logits.grad is not None and model.logits.grad.abs().sum() > 0


def test_train_step_returns_float_and_lowers_the_loss():
    model = FakeModel()
    tokens, actions = window()
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    first = train_step(model, opt, tokens, actions)
    assert type(first) is float
    for _ in range(20):
        last = train_step(model, opt, tokens, actions)
    assert last < first


def test_train_step_sets_train_mode():
    model = FakeModel()
    model.eval()
    train_step(model, torch.optim.SGD(model.parameters(), lr=0.1), *window())
    assert model.training


def test_with_token_gru_starts_near_log_k():
    """Wired to the real model: an untrained TokenGRU spreads its mass over the K codes."""
    torch.manual_seed(0)
    model = TokenGRU(torch.randn(K, 4), hidden=32)
    loss, logits = loss_fn(model, *window())
    assert logits.shape == (B, L, 8, 8, K)
    assert abs(loss.item() - math.log(K)) < 0.3
