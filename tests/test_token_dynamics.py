"""Spec for TokenGRU in worldmodel/models/token_dynamics.py. Fails until you implement it.

Small sizes throughout (K = 16 codes of dim 4) so the tests run in seconds on the CPU. The grid is
always 8x8, like the real tokens.
"""

import pytest
import torch
from torch import nn

from worldmodel.models.token_dynamics import GRID, TokenGRU

K, D, B, L, HIDDEN = 16, 4, 3, 6, 32


def codebook(seed=1234):
    # A seed different from make()'s torch.manual_seed, so a fresh nn.Embedding can't equal it by chance.
    return torch.randn(K, D, generator=torch.Generator().manual_seed(seed))


def differs(x, y, tol=1e-4):
    """A real difference, not float summation-order noise (~1e-8), which allclose would also flag."""
    return (x - y).abs().max().item() > tol


def make(mode="codebook", num_layers=1, seed=0):
    torch.manual_seed(seed)
    return TokenGRU(codebook(), hidden=HIDDEN, num_layers=num_layers, input_mode=mode)


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, L, GRID, GRID), generator=g), torch.randint(5, (B, L), generator=g)


# ---- shapes and the input table -----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["codebook", "learned"])
@pytest.mark.parametrize("num_layers", [1, 2])
def test_shapes(mode, num_layers):
    model = make(mode, num_layers)
    tokens, a = batch()
    logits, h = model(tokens, a)
    assert logits.shape == (B, L, GRID, GRID, K) and logits.dtype == torch.float32
    assert h.shape == (num_layers, B, HIDDEN)
    assert model.num_codes == K and model.hidden == HIDDEN and model.num_layers == num_layers


def test_codebook_mode_table_is_a_frozen_buffer():
    cb = codebook()
    model = TokenGRU(cb, hidden=HIDDEN, input_mode="codebook")
    torch.testing.assert_close(model.input_table, cb)
    assert not any(p is model.input_table for p in model.parameters()), "the optimizer must not see the codebook"
    assert not model.input_table.requires_grad
    assert any(torch.equal(v, cb) for v in model.state_dict().values()), "the codebook must be saved with the model"
    cb.add_(1.0)  # the caller's tensor must not be aliased
    assert differs(model.input_table, cb)


def test_codebook_mode_table_survives_training():
    model = make("codebook")
    before = model.input_table.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    tokens, a = batch()
    logits, _ = model(tokens, a)
    logits.square().mean().backward()
    opt.step()
    torch.testing.assert_close(model.input_table, before)


def test_learned_mode_table_is_a_fresh_parameter():
    model = make("learned")
    assert model.input_table.shape == (K, D)
    assert any(p is model.input_table for p in model.parameters())
    assert differs(model.input_table, codebook()), "the ablation starts from a fresh table"
    tokens, a = batch()
    logits, _ = model(tokens, a)
    logits.square().mean().backward()
    assert model.input_table.grad is not None and model.input_table.grad.abs().sum() > 0


def test_unknown_input_mode_raises():
    with pytest.raises(ValueError):
        TokenGRU(codebook(), hidden=HIDDEN, input_mode="onehot")


# ---- embed / forward_embedded --------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_embed_is_a_table_lookup(mode):
    model = make(mode)
    tokens, _ = batch()
    z = model.embed(tokens)
    assert z.shape == (B, L, GRID, GRID, D)
    torch.testing.assert_close(z, model.input_table[tokens])


def test_forward_equals_forward_embedded_of_embed():
    model = make()
    tokens, a = batch()
    l1, h1 = model(tokens, a)
    l2, h2 = model.forward_embedded(model.embed(tokens), a)
    torch.testing.assert_close(l1, l2)
    torch.testing.assert_close(h1, h2)


def test_gradients_reach_embedded_input():
    """Straight-through feedback builds z from probabilities and needs d(loss)/dz."""
    model = make()
    tokens, a = batch()
    z = model.embed(tokens).detach().requires_grad_(True)
    logits, _ = model.forward_embedded(z, a)
    logits[:, -1].sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_soft_inputs_are_accepted():
    """forward_embedded must work on vectors that are not rows of the table (probs @ table)."""
    model = make()
    _, a = batch()
    probs = torch.softmax(torch.randn(B, L, GRID, GRID, K), dim=-1)
    logits, _ = model.forward_embedded(probs @ model.input_table, a)
    assert logits.shape == (B, L, GRID, GRID, K) and torch.isfinite(logits).all()


# ---- dynamics-model properties -------------------------------------------------------------------


@pytest.mark.parametrize("num_layers", [1, 2])
def test_causal(num_layers):
    model = make(num_layers=num_layers)
    tokens, a = batch()
    t2, a2 = tokens.clone(), a.clone()
    t2[:, 3:] = (t2[:, 3:] + 1) % K
    a2[:, 3:] = (a2[:, 3:] + 1) % 5
    l1, _ = model(tokens, a)
    l2, _ = model(t2, a2)
    torch.testing.assert_close(l1[:, :3], l2[:, :3])
    assert differs(l1[:, 3:], l2[:, 3:])


@pytest.mark.parametrize("num_layers", [1, 2])
def test_chunked_equals_full(num_layers):
    """rollout calls the model one step at a time, passing h along; that must match one long call."""
    model = make(num_layers=num_layers)
    tokens, a = batch()
    full, h_full = model(tokens, a)
    first, h = model(tokens[:, :2], a[:, :2])
    rest, h_end = model(tokens[:, 2:], a[:, 2:], h)
    torch.testing.assert_close(torch.cat([first, rest], dim=1), full)
    torch.testing.assert_close(h_end, h_full)


def test_action_changes_the_prediction():
    model = make()
    tokens, a = batch()
    l1, _ = model(tokens, a)
    l2, _ = model(tokens, (a + 1) % 5)
    assert differs(l1[:, 0], l2[:, 0])


def test_cell_position_matters():
    """The same tokens in different cells must give different inputs (flatten, not average/sum)."""
    model = make()
    a = torch.zeros(1, 1, dtype=torch.int64)
    top_left = torch.zeros(1, 1, GRID, GRID, dtype=torch.int64)
    top_left[..., 0, 0] = 5
    bottom_right = torch.zeros_like(top_left)
    bottom_right[..., GRID - 1, GRID - 1] = 5
    l1, _ = model(top_left, a)
    l2, _ = model(bottom_right, a)
    assert differs(l1, l2)


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_can_memorize_a_few_sequences(mode):
    """Teacher-forced cross-entropy on 4 fixed random token sequences should reach ~100% accuracy.

    Checks that every piece (lookup, flatten, GRU, head, reshape) can be trained end to end.
    """
    torch.manual_seed(0)
    model = TokenGRU(codebook(), hidden=64, input_mode=mode)
    g = torch.Generator().manual_seed(1)
    seq = torch.randint(K, (4, 5, GRID, GRID), generator=g)
    a = torch.randint(5, (4, 4), generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(400):
        logits, _ = model(seq[:, :-1], a)
        loss = nn.functional.cross_entropy(logits.reshape(-1, K), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (logits.argmax(-1) == seq[:, 1:]).float().mean().item()
    assert acc > 0.98, f"accuracy {acc:.3f} after 400 steps"
