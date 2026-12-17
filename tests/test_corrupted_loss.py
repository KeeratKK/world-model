"""Spec for `corrupted_loss` in worldmodel/training/token_losses.py. Fails until you implement it.

A recording fake (predicts input + 1) makes every pass's input computable by hand; a real
TokenGRU checks the equality with loss_fn and where the gradients go.
"""

import pytest
import torch

from worldmodel.models.token_dynamics import GRID, TokenGRU
from worldmodel.training.token_losses import corrupted_loss, loss_fn

K, B, L = 16, 5, 7


def gru(seed=0):
    torch.manual_seed(seed)
    return TokenGRU(torch.randn(K, 4), hidden=32)


def data(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, L + 1, GRID, GRID), generator=g), torch.randint(5, (B, L), generator=g)


def gen(seed=7):
    return torch.Generator().manual_seed(seed)


def draws(seed, max_rate, burn_in):
    """The mask, drawn exactly as the docstring specifies."""
    g = gen(seed)
    r = torch.rand(B, generator=g) * max_rate
    mask = torch.rand((B, L, GRID, GRID), generator=g) < r[:, None, None, None]
    mask[:, :burn_in] = False
    return mask


class PlusOne(torch.nn.Module):
    """Predicts (input token + 1) mod K in every cell; records every call."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(5.0))
        self.calls = []

    def forward(self, tokens, a, h=None):
        self.calls.append((tokens.clone(), a.clone(), h))
        return torch.nn.functional.one_hot((tokens + 1) % K, K).float() * self.scale, torch.zeros(1)


def shift(pred, true_inputs):
    """Prediction of frame t at input position t (position 0 keeps the true frame)."""
    return torch.cat([true_inputs[:, :1], pred[:, :-1]], dim=1)


def test_max_rate_zero_equals_loss_fn():
    model = gru()
    tokens, actions = data()
    loss, logits = corrupted_loss(model, tokens, actions, burn_in=3, max_rate=0.0, generator=gen())
    ref_loss, ref_logits = loss_fn(model, tokens, actions)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(loss, ref_loss)


@pytest.mark.parametrize("burn_in", [1, 3])
def test_three_passes_with_the_same_mask_and_the_right_shift(burn_in):
    model = PlusOne()
    tokens, actions = data(seed=1)
    corrupted_loss(model, tokens, actions, burn_in=burn_in, max_rate=1.0, generator=gen(5))
    mask = draws(5, 1.0, burn_in)
    assert mask.any() and (~mask[:, burn_in:]).any(), "test setup: some cells marked, some not"

    assert len(model.calls) == 3, "pass 1, pass 2, final: one full-window call each"
    true_in = tokens[:, :-1]
    for inp, a, h in model.calls:
        assert inp.shape == true_in.shape and h is None
        torch.testing.assert_close(a, actions)

    torch.testing.assert_close(model.calls[0][0], true_in, msg="pass 1 must see the true frames")
    p1 = (true_in + 1) % K
    in2 = torch.where(mask, shift(p1, true_in), true_in)
    torch.testing.assert_close(model.calls[1][0], in2, msg="pass 2: P1 (prediction of frame t) at marked cells")
    p2 = (in2 + 1) % K
    in3 = torch.where(mask, shift(p2, true_in), true_in)
    torch.testing.assert_close(model.calls[2][0], in3, msg="final: P2 at the SAME marked cells")


def test_burn_in_stays_clean_and_unmarked_cells_are_true():
    model = PlusOne()
    tokens, actions = data(seed=2)
    corrupted_loss(model, tokens, actions, burn_in=4, max_rate=1.0, generator=gen(9))
    final = model.calls[2][0]
    torch.testing.assert_close(final[:, :4], tokens[:, :4])
    mask = draws(9, 1.0, 4)
    torch.testing.assert_close(final[~mask], tokens[:, :-1][~mask])


def test_never_feeds_a_frame_from_the_future():
    # A model that predicts perfectly: P1 = the true next frames. Shifted correctly, the swapped-in
    # prediction of frame t IS the true frame t, so the corrupted inputs equal the clean ones.
    # Swapping in P[:, t] instead would leak frame t+1 into position t.
    class Oracle(PlusOne):
        def __init__(self, tokens):
            super().__init__()
            self.tokens = tokens

        def forward(self, tokens, a, h=None):
            self.calls.append((tokens.clone(), a.clone(), h))
            return torch.nn.functional.one_hot(self.tokens[:, 1:], K).float() * self.scale, torch.zeros(1)

    tokens, actions = data(seed=3)
    model = Oracle(tokens)
    corrupted_loss(model, tokens, actions, burn_in=1, max_rate=1.0, generator=gen())
    for inp, _, _ in model.calls:
        torch.testing.assert_close(inp, tokens[:, :-1])


def test_only_the_final_pass_has_gradients():
    model = gru()
    tokens, actions = data()
    seen = []
    model.register_forward_hook(lambda m, i, o: seen.append(o[0].requires_grad))
    loss, _ = corrupted_loss(model, tokens, actions, burn_in=2, max_rate=1.0, generator=gen())
    assert seen == [False, False, True]
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_loss_is_ce_of_the_final_logits_against_the_truth():
    model = gru()
    tokens, actions = data()
    loss, logits = corrupted_loss(model, tokens, actions, burn_in=2, max_rate=1.0, generator=gen())
    logp = torch.log_softmax(logits, dim=-1)
    ref = -logp.gather(-1, tokens[:, 1:, ..., None]).squeeze(-1).mean()
    torch.testing.assert_close(loss, ref)


def test_corruption_changes_the_result_and_is_reproducible():
    model = gru()
    tokens, actions = data()
    a, _ = corrupted_loss(model, tokens, actions, burn_in=2, max_rate=1.0, generator=gen(4))
    b, _ = corrupted_loss(model, tokens, actions, burn_in=2, max_rate=1.0, generator=gen(4))
    clean, _ = loss_fn(model, tokens, actions)
    torch.testing.assert_close(a, b)
    assert (a - clean).abs().item() > 1e-4


def test_inputs_untouched():
    model = gru()
    tokens, actions = data()
    t0, a0 = tokens.clone(), actions.clone()
    corrupted_loss(model, tokens, actions, burn_in=2, max_rate=1.0, generator=gen())
    assert torch.equal(tokens, t0) and torch.equal(actions, a0)
