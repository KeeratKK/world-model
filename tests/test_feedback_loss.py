"""Spec for `feedback_loss` in worldmodel/training/token_losses.py. Fails until you implement it.

The key check: with p = 0 it must equal the teacher-forced loss_fn exactly (the control run).
Recording fake models check which frame is fed at every feedback step.
"""

import pytest
import torch

from worldmodel.models.token_dynamics import GRID, TokenGRU
from worldmodel.training.token_losses import feedback_loss, loss_fn

K, B = 16, 6


def gru(seed=0):
    torch.manual_seed(seed)
    return TokenGRU(torch.randn(K, 4), hidden=32)


def data(C=4, N=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, C + N + 1, GRID, GRID), generator=g), torch.randint(5, (B, C + N), generator=g)


def gen(seed=7):
    return torch.Generator().manual_seed(seed)


class PlusOne(torch.nn.Module):
    """Predicts (input token + 1) mod K in every cell; records the frames and actions it is fed."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(5.0))  # something to differentiate
        self.inputs, self.actions, self.hs = [], [], []

    def forward(self, tokens, a, h=None):
        self.inputs.append(tokens.clone())
        self.actions.append(a.clone())
        self.hs.append(h)
        logits = torch.nn.functional.one_hot((tokens + 1) % K, K).float() * self.scale
        return logits, torch.full((1,), float(len(self.inputs)))


def reference_ce(logits, targets):
    logp = torch.log_softmax(logits, dim=-1)
    return -logp.gather(-1, targets[..., None]).squeeze(-1).mean()


# ---- p = 0 is teacher forcing ------------------------------------------------------------------------


@pytest.mark.parametrize("C,N", [(4, 5), (1, 6), (8, 16)])
def test_p0_equals_loss_fn(C, N):
    model = gru()
    tokens, actions = data(C, N)
    loss, logits = feedback_loss(model, tokens, actions, burn_in=C, p=0.0, generator=gen())
    ref_loss, ref_logits = loss_fn(model, tokens, actions)
    assert logits.shape == (B, C + N, GRID, GRID, K)
    torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)


def test_no_feedback_steps():
    model = gru()
    tokens, actions = data(C=6, N=0)
    loss, logits = feedback_loss(model, tokens, actions, burn_in=6, p=1.0, generator=gen())
    torch.testing.assert_close(loss, loss_fn(model, tokens, actions)[0], atol=1e-5, rtol=1e-5)


# ---- the loop ----------------------------------------------------------------------------------------


def test_calls_actions_and_h():
    model = PlusOne()
    C, N = 4, 5
    tokens, actions = data(C, N)
    feedback_loss(model, tokens, actions, burn_in=C, p=0.5, generator=gen())
    assert [x.shape[1] for x in model.inputs] == [C] + [1] * N, "one burn-in call, then one per step"
    assert model.hs[0] is None
    for k in range(N):
        torch.testing.assert_close(model.actions[k + 1], actions[:, C + k : C + k + 1])
        assert model.hs[k + 1] is not None and model.hs[k + 1].item() == k + 1, "carry h from the previous call"
    torch.testing.assert_close(model.inputs[0], tokens[:, :C])
    torch.testing.assert_close(model.actions[0], actions[:, :C])


def test_p1_feeds_back_own_predictions():
    model = PlusOne()
    C, N = 4, 5
    tokens, actions = data(C, N)
    feedback_loss(model, tokens, actions, burn_in=C, p=1.0, generator=gen())
    for k in range(N):
        torch.testing.assert_close(model.inputs[k + 1][:, 0], (tokens[:, C - 1] + k + 1) % K)


@pytest.mark.parametrize("p", [0.3, 0.5, 0.8])
def test_mixed_inputs_follow_the_coin_flips(p):
    model = PlusOne()
    C, N = 3, 8
    tokens, actions = data(C, N, seed=2)
    feedback_loss(model, tokens, actions, burn_in=C, p=p, generator=gen(11))
    use_pred = torch.rand((B, N), generator=gen(11)) < p
    assert use_pred.any() and (~use_pred).any(), "test setup: both kinds of step should occur"
    prev = tokens[:, C - 1]
    for k in range(N):
        fed = model.inputs[k + 1][:, 0]
        want = torch.where(use_pred[:, k, None, None], (prev + 1) % K, tokens[:, C + k])
        torch.testing.assert_close(fed, want, msg=f"step {k}: wrong input frame for some window")
        prev = fed


def test_loss_is_mean_ce_over_all_positions():
    model = gru()
    C, N = 4, 5
    tokens, actions = data(C, N)
    loss, logits = feedback_loss(model, tokens, actions, burn_in=C, p=1.0, generator=gen())
    torch.testing.assert_close(loss, reference_ce(logits, tokens[:, 1:]))


def test_p1_matches_one_pass_over_the_fed_sequence():
    # A causal GRU fed [true burn-in, own predictions] in one call must give the same logits.
    model = gru()
    C, N = 4, 6
    tokens, actions = data(C, N)
    _, logits = feedback_loss(model, tokens, actions, burn_in=C, p=1.0, generator=gen())
    preds = logits[:, C - 1 : C + N - 1].argmax(-1)
    full = torch.cat([tokens[:, :C], preds], dim=1)
    ref, _ = model(full, actions)
    torch.testing.assert_close(logits, ref, atol=1e-5, rtol=1e-5)


def test_gradients_reach_the_model_and_runs_are_reproducible():
    model = gru()
    tokens, actions = data()
    loss, _ = feedback_loss(model, tokens, actions, burn_in=4, p=0.5, generator=gen(3))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    again, _ = feedback_loss(model, tokens, actions, burn_in=4, p=0.5, generator=gen(3))
    torch.testing.assert_close(loss.detach(), again.detach())


def test_inputs_untouched():
    model = gru()
    tokens, actions = data()
    t0, a0 = tokens.clone(), actions.clone()
    feedback_loss(model, tokens, actions, burn_in=4, p=1.0, generator=gen())
    assert torch.equal(tokens, t0) and torch.equal(actions, a0)
