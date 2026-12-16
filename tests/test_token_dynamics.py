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


# ---- input centering (fit_input_stats) -----------------------------------------------------------


def frames_with_constant_background(n=500, seed=0):
    """Mostly code 0 everywhere (the 'background'), a few random codes in random cells (the 'objects')."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.zeros(n, GRID, GRID, dtype=torch.int64)
    for i in range(n):
        cells = torch.randint(GRID * GRID, (3,), generator=g)
        tokens[i].view(-1)[cells] = torch.randint(1, K, (3,), generator=g)
    return tokens


def test_input_stats_start_as_identity_and_are_buffers():
    model = make()
    assert torch.equal(model.input_mean, torch.zeros(GRID * GRID * D))
    assert model.input_scale.item() == 1.0
    params = list(model.parameters())
    assert not any(p is model.input_mean or p is model.input_scale for p in params)
    assert {"input_mean", "input_scale"} <= set(model.state_dict())


def test_fit_input_stats_centers_and_scales_the_input():
    model = make()
    tokens = frames_with_constant_background()
    model.fit_input_stats(tokens)
    z = model.embed(tokens).reshape(len(tokens), -1)
    x = (z - model.input_mean) / model.input_scale
    assert x.mean(0).abs().max() < 1e-4, "every input dimension has mean ~0 on the fitted frames"
    assert x.std().item() == pytest.approx(1.0, rel=1e-3), "one global scale: overall std ~1"
    # one scale, not one per dimension: dimensions keep their relative spread
    per_dim = x.std(0)
    assert per_dim.max() / per_dim[per_dim > 0].min() > 2


def test_fit_input_stats_removes_the_constant_background():
    """A frame that is all background maps to an input far smaller than before centering."""
    model = make()
    tokens = frames_with_constant_background()
    background = torch.zeros(1, GRID, GRID, dtype=torch.int64)
    raw = model.embed(background).reshape(-1)
    model.fit_input_stats(tokens)
    centered = (raw - model.input_mean) / model.input_scale
    assert centered.norm() < 0.5 * (raw / model.input_scale).norm()


def test_fit_input_stats_is_seeded_and_saved_with_the_model():
    tokens = frames_with_constant_background(n=3000)
    a, b = make(), make()
    a.fit_input_stats(tokens, max_frames=1000, seed=3)
    b.fit_input_stats(tokens, max_frames=1000, seed=3)
    torch.testing.assert_close(a.input_mean, b.input_mean)
    c = make()
    c.load_state_dict(a.state_dict())
    torch.testing.assert_close(c.input_mean, a.input_mean)
    torch.testing.assert_close(c.input_scale, a.input_scale)
    tok, act = batch()
    torch.testing.assert_close(c(tok, act)[0], a(tok, act)[0])


# ---- head options (full / factorized, none / relu) -----------------------------------------------

M = 6  # head_dim in these tests


def make_head(head="factorized", act="none", seed=0):
    torch.manual_seed(seed)
    return TokenGRU(codebook(), hidden=HIDDEN, head=head, head_dim=M, head_act=act)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("head,act", [("full", "none"), ("factorized", "none"), ("factorized", "relu")])
def test_head_shapes(head, act):
    model = make_head(head, act)
    tokens, a = batch()
    logits, h = model(tokens, a)
    assert logits.shape == (B, L, GRID, GRID, K) and h.shape == (1, B, HIDDEN)
    out = torch.randn(B, L, HIDDEN)
    assert model.head_logits(out).shape == (B, L, GRID, GRID, K)


def test_default_head_is_the_full_head():
    """Existing checkpoints and configs keep working: no head arguments = the full head."""
    torch.manual_seed(0)
    default = TokenGRU(codebook(), hidden=HIDDEN)
    assert n_params(default) == n_params(make_head("full"))


def test_factorized_parameter_count():
    """Full head: hidden*64K + 64K. Factorized: hidden*64m + 64m (per-cell features) + m*K + K (ONE
    shared map). 64 separate (m -> K) maps would add 63 * (m*K + K) more."""
    full, fact = make_head("full"), make_head("factorized")
    full_head = HIDDEN * 64 * K + 64 * K
    fact_head = HIDDEN * 64 * M + 64 * M + M * K + K
    assert n_params(full) - n_params(fact) == full_head - fact_head
    assert n_params(make_head("factorized", "relu")) == n_params(fact), "ReLU adds no parameters"


def test_forward_uses_head_logits():
    model = make_head("factorized", "relu")
    tokens, a = batch()
    logits, _ = model(tokens, a)
    z = model.embed(tokens)
    x = model.input_proj((z.reshape(B, L, -1) - model.input_mean) / model.input_scale)
    out, _ = model.gru(torch.cat([x, nn.functional.one_hot(a, 5).float()], -1))
    torch.testing.assert_close(model.head_logits(out), logits)


def test_shared_map_is_the_same_for_every_cell():
    """Every cell's logits are (one shared m->K map) applied to that cell's m features, so the
    logits of all 64 cells lie in the same (m+1)-dimensional affine subspace of R^K. With m < K-1,
    the 64 x K matrix of centered logits has rank <= m. Separate maps per cell would not."""
    for act in ("none", "relu"):
        model = make_head("factorized", act)
        logits = model.head_logits(torch.randn(1, 1, HIDDEN))[0, 0].reshape(64, K)
        bias_free = logits - logits.mean(0, keepdim=True)
        assert torch.linalg.matrix_rank(bias_free.double(), atol=1e-4).item() <= M


@pytest.mark.parametrize("head", ["full", "factorized"])
def test_linear_heads_are_affine(head):
    model = make_head(head, "none")
    o1, o2 = torch.randn(2, 1, 1, HIDDEN).unbind(0)
    mix = model.head_logits(0.3 * o1 + 0.7 * o2)
    torch.testing.assert_close(mix, 0.3 * model.head_logits(o1) + 0.7 * model.head_logits(o2))


def test_relu_head_is_not_affine_and_relu_is_on_the_features_not_the_logits():
    model = make_head("factorized", "relu")
    o1, o2 = (3 * torch.randn(2, 1, 1, HIDDEN)).unbind(0)
    mix = model.head_logits(0.3 * o1 + 0.7 * o2)
    assert differs(mix, 0.3 * model.head_logits(o1) + 0.7 * model.head_logits(o2))
    assert (model.head_logits(o1) < 0).any(), "logits must be able to go negative (ReLU before the shared map)"


@pytest.mark.parametrize("head,act", [("tiny", "none"), ("factorized", "gelu"), ("full", "relu")])
def test_bad_head_options_raise(head, act):
    with pytest.raises(ValueError):
        TokenGRU(codebook(), hidden=HIDDEN, head=head, head_dim=M, head_act=act)


@pytest.mark.parametrize("act", ["none", "relu"])
def test_factorized_head_can_memorize(act):
    torch.manual_seed(0)
    model = TokenGRU(codebook(), hidden=64, head="factorized", head_dim=16, head_act=act)
    g = torch.Generator().manual_seed(1)
    seq = torch.randint(K, (4, 5, GRID, GRID), generator=g)
    a = torch.randint(5, (4, 4), generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(600):
        logits, _ = model(seq[:, :-1], a)
        loss = nn.functional.cross_entropy(logits.reshape(-1, K), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (logits.argmax(-1) == seq[:, 1:]).float().mean().item()
    assert acc > 0.95, f"accuracy {acc:.3f} after 600 steps"
