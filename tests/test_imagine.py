"""Spec for `imagine` in worldmodel/models/token_dynamics.py. Fails until you implement it.

Mostly small fake models with the `logits, h = model(tokens, a, h)` interface, each built so that
one specific mistake gives a visibly wrong answer, plus one consistency check on a real TokenGRU.
"""

import pytest
import torch

from worldmodel.models.token_dynamics import GRID, TokenGRU, imagine

K = 16


def peak(token_ids: torch.Tensor) -> torch.Tensor:
    """(B, L, 8, 8) ids -> (B, L, 8, 8, K) logits whose argmax is exactly those ids."""
    return torch.nn.functional.one_hot(token_ids % K, K).float() * 5.0


class PlusOne(torch.nn.Module):
    """Predicts every cell's next token as (its current token + 1) mod K. Ignores actions and h."""

    def forward(self, tokens, a, h=None):
        return peak(tokens + 1), torch.zeros(1)


class ActionIsToken(torch.nn.Module):
    """Predicts that every cell of the next frame holds the token id = the action taken."""

    def forward(self, tokens, a, h=None):
        B, L = a.shape
        return peak(a[:, :, None, None].expand(B, L, GRID, GRID)), torch.zeros(1)


class Counter(torch.nn.Module):
    """h counts the frames seen so far (across calls); predicts token id = that count, in every cell.

    After reading C context frames the first prediction is C, then C+1, ... - but only if h is
    carried from call to call and the whole context is read.
    """

    def forward(self, tokens, a, h=None):
        B, L = a.shape
        seen = torch.zeros(B, dtype=torch.long) if h is None else h
        counts = seen[:, None] + torch.arange(1, L + 1)  # (B, L)
        return peak(counts[:, :, None, None].expand(B, L, GRID, GRID)), counts[:, -1]


class Recorder(PlusOne):
    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, tokens, a, h=None):
        assert tokens.shape[1] == a.shape[1], "every call needs exactly one action per frame"
        self.lengths.append(tokens.shape[1])
        return super().forward(tokens, a, h)


def data(B=3, C=4, H=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, C, GRID, GRID), generator=g), torch.randint(5, (B, C - 1 + H), generator=g)


def test_shape_and_dtype():
    context, actions = data(B=3, C=4, H=5)
    out = imagine(PlusOne(), context, actions)
    assert out.shape == (3, 5, GRID, GRID) and out.dtype == torch.int64


def test_feeds_back_its_own_predictions_per_cell():
    # PlusOne from the last context frame: +1, +2, ..., +H, cell by cell. Re-feeding the last TRUE
    # frame every step would give +1 at every step.
    context, actions = data(C=4, H=5)
    out = imagine(PlusOne(), context, actions)
    for k in range(5):
        torch.testing.assert_close(out[:, k], (context[:, -1] + k + 1) % K)


def test_action_alignment():
    # Prediction k must come from actions[:, C-1+k] (the action taken in the frame before it).
    context, actions = data(C=4, H=5)
    out = imagine(ActionIsToken(), context, actions)
    for k in range(5):
        assert (out[:, k] == actions[:, 3 + k, None, None]).all(), f"step {k} used the wrong action"


def test_reads_the_whole_context_and_keeps_h():
    # Expected C, C+1, ..., C+H-1. Reading only the last context frame starts at 1; dropping h
    # between calls repeats the same value.
    C, H = 6, 4
    context, actions = data(C=C, H=H)
    out = imagine(Counter(), context, actions)
    for k in range(H):
        assert (out[:, k] == C + k).all(), f"step {k}: expected {C + k}, got {out[0, k, 0, 0].item()}"


def test_one_burn_in_call_then_single_frames():
    model = Recorder()
    context, actions = data(C=8, H=6)
    imagine(model, context, actions)
    assert model.lengths == [8, 1, 1, 1, 1, 1]


@pytest.mark.parametrize("C,H", [(1, 5), (4, 1), (1, 1)])
def test_edge_sizes(C, H):
    context, actions = data(C=C, H=H)
    out = imagine(PlusOne(), context, actions)
    assert out.shape == (3, H, GRID, GRID)
    torch.testing.assert_close(out[:, -1], (context[:, -1] + H) % K)


def test_matches_one_full_pass_on_a_real_gru():
    # A GRU is causal and deterministic: running [context, predictions[:-1]] through it in one call
    # must reproduce, at positions C-1 ..., exactly the logits that produced the predictions.
    torch.manual_seed(0)
    model = TokenGRU(torch.randn(K, 4), hidden=32).eval()
    C, H = 5, 7
    context, actions = data(C=C, H=H, seed=1)
    out = imagine(model, context, actions)
    full = torch.cat([context, out[:, :-1]], dim=1)
    logits, _ = model(full, actions)
    torch.testing.assert_close(logits[:, C - 1 :].argmax(-1), out)


def test_no_grad_and_inputs_untouched():
    torch.manual_seed(0)
    model = TokenGRU(torch.randn(K, 4), hidden=32)
    context, actions = data()
    c0, a0 = context.clone(), actions.clone()

    seen = []
    model.register_forward_hook(lambda m, i, o: seen.append(o[0].requires_grad))
    imagine(model, context, actions)
    assert seen and not any(seen), "run under torch.no_grad(): no graph is needed to measure"
    assert torch.equal(context, c0) and torch.equal(actions, a0)
