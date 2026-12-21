"""Spec for `masked_corruption_loss` in worldmodel/training/token_losses.py. Fails until you implement it."""

import pytest
import torch
from torch import nn

from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.training.token_losses import loss_fn, masked_corruption_loss

K, B, F = 16, 5, 7
M = torch.tensor([0, 1, 2, 4, 5])  # F-2 = 5 is the largest allowed


def make():
    """Weights larger than the real init: near-uniform predictions give every frame almost the same
    loss, and then a missing mask can hide inside the tolerance."""
    torch.manual_seed(0)
    model = TokenTransformer(torch.randn(K, 4), d_model=32, n_layers=2, n_heads=4, dropout=0.0, max_frames=F)
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, 0.0, 0.3)
    return model


def data(seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(K, (B, F, 8, 8), generator=g)
    return tokens, (tokens + 1) % K, torch.randint(5, (B, F - 1), generator=g)  # replacement differs in every cell


def corrupted(b, t):
    """Frame t of window b, straight from the definition."""
    return F - 1 - int(M[b]) <= t <= F - 2


def record(model):
    calls = []
    model.register_forward_hook(lambda mod, inp, out: calls.append(tuple(x.clone() for x in inp[:2])))
    return calls


def test_m_zero_equals_loss_fn():
    model = make()
    tokens, repl, actions = data()
    loss, logits = masked_corruption_loss(model, tokens, repl, torch.zeros(B, dtype=torch.long), actions)
    ref_loss, ref_logits = loss_fn(model, tokens, actions)
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(logits, ref_logits)


def test_inputs_are_replaced_in_exactly_the_m_most_recent_context_frames():
    model = make()
    calls = record(model)
    tokens, repl, actions = data()
    masked_corruption_loss(model, tokens, repl, M, actions)
    assert len(calls) == 1, "one model call"
    x, a = calls[0]
    assert torch.equal(a, actions)
    for b in range(B):
        for t in range(F):
            want = repl if corrupted(b, t) else tokens
            assert torch.equal(x[b, t], want[b, t]), f"window {b} (m={int(M[b])}), frame {t}"


@pytest.mark.parametrize("corrupt_inputs", [True, False])
def test_loss_is_the_mean_over_cells_of_clean_frames_against_the_truth(corrupt_inputs):
    model = make()
    tokens, repl, actions = data()
    loss, logits = masked_corruption_loss(model, tokens, repl, M, actions, corrupt_inputs)
    assert logits.shape == (B, F - 1, 8, 8, K)
    logp = torch.log_softmax(logits, -1)
    cells = [-logp[b, t - 1, i, j, tokens[b, t, i, j]]
             for b in range(B) for t in range(1, F) if not corrupted(b, t) for i in range(8) for j in range(8)]
    torch.testing.assert_close(loss, torch.stack(cells).mean())


def test_control_reads_the_truth():
    model = make()
    calls = record(model)
    tokens, repl, actions = data()
    masked_corruption_loss(model, tokens, repl, M, actions, corrupt_inputs=False)
    assert len(calls) == 1 and torch.equal(calls[0][0], tokens)


def test_replacement_outside_the_corrupted_frames_is_never_used():
    model = make()
    tokens, repl, actions = data()
    junk = repl.clone()
    for b in range(B):
        for t in range(F):
            if not corrupted(b, t):
                junk[b, t] = 0
    a, _ = masked_corruption_loss(model, tokens, repl, M, actions)
    b, _ = masked_corruption_loss(model, tokens, junk, M, actions)
    torch.testing.assert_close(a, b)


def test_targets_of_corrupted_frames_do_not_matter():
    model = make()
    tokens, repl, actions = data()
    other = tokens.clone()
    for b in range(B):
        for t in range(F):
            if corrupted(b, t):
                other[b, t] = (other[b, t] + 5) % K  # hidden from the inputs (replaced) and from the loss
    a, _ = masked_corruption_loss(model, tokens, repl, M, actions)
    b, _ = masked_corruption_loss(model, other, repl, M, actions)
    torch.testing.assert_close(a, b)


def test_gradients_flow_and_arguments_are_untouched():
    model = make()
    tokens, repl, actions = data()
    before = [x.clone() for x in (tokens, repl, M, actions)]
    loss, _ = masked_corruption_loss(model, tokens, repl, M, actions)
    loss.backward()
    assert loss.ndim == 0 and all(p.grad is not None for p in model.parameters())
    assert all(torch.equal(x, y) for x, y in zip(before, (tokens, repl, M, actions)))
