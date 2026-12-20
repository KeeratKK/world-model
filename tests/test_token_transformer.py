"""Spec for worldmodel/models/token_transformer.py. Fails until you implement it.

Small sizes (K = 16 codes of dim 4, d_model 32, 2 layers) so everything runs in seconds on the CPU.
Most tests are "perturb one input, see which outputs move": they pin down exactly what each output
may depend on (causality inside a frame, across frames, and through actions).
"""

import pytest
import torch
from torch import nn

from worldmodel.models.token_transformer import (
    CELLS,
    GRID,
    TOKENS_PER_FRAME,
    Block,
    CausalSelfAttention,
    TokenTransformer,
)

K, D, B, L, DM, MAXF = 16, 4, 3, 4, 32, 5  # L transitions -> L+1 frames <= MAXF


def codebook(seed=1234):
    return torch.randn(K, D, generator=torch.Generator().manual_seed(seed))


def differs(x, y, tol=1e-5):
    """A real difference, not float summation-order noise. Empty slices never differ."""
    return x.numel() > 0 and (x - y).abs().max().item() > tol


def make(mode="codebook", dropout=0.0, seed=0, max_frames=MAXF):
    torch.manual_seed(seed)
    m = TokenTransformer(codebook(), d_model=DM, n_layers=2, n_heads=4, dropout=dropout,
                         max_frames=max_frames, input_mode=mode)
    return m.eval()


def batch(n_trans=L, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, n_trans + 1, GRID, GRID), generator=g), torch.randint(5, (B, n_trans), generator=g)


def bump_cell(tokens, frame, cell):
    """Change cell `cell` (raster index) of frame `frame` to a different code."""
    t = tokens.clone()
    i, j = divmod(cell, GRID)
    t[:, frame, i, j] = (t[:, frame, i, j] + 1) % K
    return t


def flat(logits):
    """(B, L, 8, 8, K) -> (B, L, 64, K): cell index in raster order."""
    return logits.reshape(*logits.shape[:2], CELLS, K)


# ---- attention and block ------------------------------------------------------------------------


def test_attention_shape_and_causality():
    torch.manual_seed(0)
    attn = CausalSelfAttention(DM, 4).eval()
    x = torch.randn(2, 10, DM)
    y = attn(x)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 6] += 1.0
    y2 = attn(x2)
    assert not differs(y[:, :6], y2[:, :6]), "outputs before position 6 must not see position 6"
    assert differs(y[:, 6:], y2[:, 6:]), "outputs from position 6 on should see it"


def test_attention_rejects_bad_heads():
    with pytest.raises(ValueError):
        CausalSelfAttention(30, 4)


def test_attention_attends_beyond_self():
    """A mask that only lets each position see itself would pass the causality test above."""
    torch.manual_seed(0)
    attn = CausalSelfAttention(DM, 4).eval()
    x = torch.randn(2, 10, DM)
    x2 = x.clone()
    x2[:, 0] += 1.0
    assert differs(attn(x)[:, 9], attn(x2)[:, 9]), "the last position should see the first"


def test_block_is_residual_and_causal():
    torch.manual_seed(0)
    blk = Block(DM, 4).eval()
    lns = [m for m in blk.modules() if isinstance(m, nn.LayerNorm)]
    assert len(lns) == 2, "pre-LN block: two LayerNorms"
    x = torch.randn(2, 10, DM)
    x2 = x.clone()
    x2[:, 6] += 1.0
    y, y2 = blk(x), blk(x2)
    assert y.shape == x.shape
    assert not differs(y[:, :6], y2[:, :6])
    # zero both residual branches' output projections -> the block is the identity (pre-LN residual)
    for m in blk.modules():
        if isinstance(m, nn.Linear) and m.out_features == DM:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
    torch.testing.assert_close(blk(x), x)


# ---- construction -------------------------------------------------------------------------------


def test_constants():
    assert (GRID, CELLS, TOKENS_PER_FRAME) == (8, 64, 65)


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_shapes_and_attributes(mode):
    m = make(mode)
    for n in (1, L):
        tokens, a = batch(n)
        logits = m(tokens, a)
        assert logits.shape == (B, n, GRID, GRID, K) and logits.dtype == torch.float32
    assert m.num_codes == K and m.d_model == DM and m.max_frames == MAXF and m.input_mode == mode
    assert m.cell_emb.num_embeddings == TOKENS_PER_FRAME and m.time_emb.num_embeddings == MAXF
    assert len(m.blocks) == 2 and isinstance(m.blocks[0], Block)
    assert m.head.in_features == DM and m.head.out_features == K


def test_unknown_input_mode():
    with pytest.raises(ValueError):
        TokenTransformer(codebook(), d_model=DM, n_layers=1, n_heads=4, input_mode="pixels")


def test_too_many_frames():
    m = make()
    tokens, a = batch(MAXF)  # MAXF + 1 frames
    with pytest.raises(ValueError):
        m(tokens, a)


def test_codebook_mode_table_is_a_frozen_buffer():
    cb = codebook()
    m = TokenTransformer(cb, d_model=DM, n_layers=1, n_heads=4, input_mode="codebook")
    torch.testing.assert_close(m.input_table, cb)
    assert not any(p is m.input_table for p in m.parameters()), "the optimizer must not see the codebook"
    assert any(torch.equal(v, cb) for v in m.state_dict().values()), "the codebook must be saved"
    cb.add_(1.0)
    assert differs(m.input_table, cb), "store a copy, not the caller's tensor"


def test_codebook_rows_drive_the_input():
    """In codebook mode, two codes with identical codebook rows are the same input."""
    cb = codebook()
    cb[3] = cb[5]
    torch.manual_seed(0)
    m = TokenTransformer(cb, d_model=DM, n_layers=2, n_heads=4, dropout=0.0, max_frames=MAXF).eval()
    tokens, a = batch()
    t3, t5 = tokens.clone(), tokens.clone()
    t3[:, 1, 2, 2] = 3
    t5[:, 1, 2, 2] = 5
    torch.testing.assert_close(m(t3, a), m(t5, a))


# ---- what each output may depend on -------------------------------------------------------------


@pytest.mark.parametrize("frame,cell", [(1, 0), (2, 37), (3, 63), (L, 10)])
def test_causal_within_and_across_frames(frame, cell):
    """Changing cell c of frame f (f >= 1): predictions of frame f's cells 0..c and of all earlier
    frames stay put; frame f's later cells and later frames may change (and do, for a random net)."""
    m = make()
    tokens, a = batch()
    base = flat(m(tokens, a))
    out = flat(m(bump_cell(tokens, frame, cell), a))
    t = frame - 1  # logits index that predicts frame f
    assert not differs(base[:, :t], out[:, :t]), "earlier frames' predictions changed"
    assert not differs(base[:, t, : cell + 1], out[:, t, : cell + 1]), \
        f"frame {frame} cells 0..{cell} must not see cell {cell} (its own target included)"
    if cell < CELLS - 1:
        assert differs(base[:, t, cell + 1 :], out[:, t, cell + 1 :]), \
            "later cells of the same frame should see it (raster-order conditioning)"
    if frame < L:
        assert differs(base[:, t + 1 :], out[:, t + 1 :]), "later frames should see it"


def test_last_cell_of_last_frame_is_never_an_input():
    m = make()
    tokens, a = batch()
    torch.testing.assert_close(m(bump_cell(tokens, L, CELLS - 1), a), m(tokens, a))


def test_frame0_is_context_for_everything():
    m = make()
    tokens, a = batch()
    base = flat(m(tokens, a))
    out = flat(m(bump_cell(tokens, 0, 63), a))
    assert differs(base[:, 0, 0], out[:, 0, 0]), "cell 0 of frame 1 should see frame 0"


@pytest.mark.parametrize("t", [0, 2, L - 1])
def test_action_conditioning(t):
    """Action t is taken in frame t: frames <= t can't see it; frame t+1 (already its cell 0) can."""
    m = make()
    tokens, a = batch()
    base = flat(m(tokens, a))
    a2 = a.clone()
    a2[:, t] = (a2[:, t] + 1) % 5
    out = flat(m(tokens, a2))
    assert not differs(base[:, :t], out[:, :t]), "a frame's prediction saw a later action"
    assert differs(base[:, t, 0], out[:, t, 0]), "cell 0 of frame t+1 must see action t"


def test_prefix_consistency():
    """A shorter window that starts at the same frame gives the same predictions for the frames it
    shares: causality plus time counted from the window start."""
    m = make()
    tokens, a = batch()
    full = m(tokens, a)
    for n in (1, 2, L - 1):
        torch.testing.assert_close(m(tokens[:, : n + 1], a[:, :n]), full[:, :n], atol=1e-5, rtol=1e-5)


def test_position_embeddings_are_all_used():
    """Every cell slot (64 = the action slot) and every frame index of a full window is looked up.
    Frame L's action slot doesn't exist, and the time row of frame L is still used by its cells."""
    m = make().train()
    tokens, a = batch()
    logits = m(tokens, a)
    nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:]).backward()
    assert m.cell_emb.weight.grad.abs().sum(dim=1).gt(0).all(), "a cell slot got no gradient"
    used = m.time_emb.weight.grad[: L + 1].abs().sum(dim=1)
    assert used.gt(0).all(), f"time rows 0..{L} should all be used, got grad norms {used.tolist()}"


def test_batch_independence():
    m = make()
    tokens, a = batch()
    out = m(tokens, a)
    t2 = tokens.clone()
    t2[1:] = (t2[1:] + 3) % K
    torch.testing.assert_close(m(t2, a)[0], out[0])


# ---- training behaviour -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_every_parameter_gets_gradient(mode):
    m = make(mode).train()
    tokens, a = batch()
    logits = m(tokens, a)
    nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:]).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, f"parameters with no gradient (unused?): {dead}"
    if mode == "codebook":
        assert m.input_table.grad is None


def test_dropout_only_in_training():
    m = make(dropout=0.5)
    tokens, a = batch()
    torch.testing.assert_close(m(tokens, a), m(tokens, a))
    m.train()
    assert differs(m(tokens, a), m(tokens, a)), "dropout should act in training mode"


def test_overfits_a_tiny_batch():
    """Memorize 2 windows: the whole path trains (gradients flow, nothing is frozen by accident).

    It does NOT check that targets line up with the right outputs: with positional embeddings a
    misaligned model memorizes a fixed batch just as well (measured: an off-by-one model also hits
    100%). Alignment is pinned by test_causal_within_and_across_frames and test_action_conditioning.
    Calibration: the reference reaches 1.00 by step 100 on 5 init seeds."""
    torch.manual_seed(0)
    m = TokenTransformer(codebook(), d_model=64, n_layers=2, n_heads=4, dropout=0.0, max_frames=3)
    g = torch.Generator().manual_seed(0)
    tokens, a = torch.randint(K, (2, 3, GRID, GRID), generator=g), torch.randint(5, (2, 2), generator=g)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        logits = m(tokens, a)
        loss = nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    acc = (m(tokens, a).argmax(-1) == tokens[:, 1:]).float().mean().item()
    assert acc > 0.99, f"train accuracy {acc:.3f} after 300 steps"
