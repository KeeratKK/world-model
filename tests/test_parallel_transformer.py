"""Spec for the parallel transformer (D54): worldmodel/models/parallel_transformer.py and the `attn_mask`
argument in token_transformer.py.

As in test_token_transformer.py, most tests are "perturb one input, see which outputs move".
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from worldmodel.eval.token_rollout import imagine_any
from worldmodel.models.parallel_transformer import ParallelTokenTransformer, frame_causal_mask, imagine_parallel
from worldmodel.models.token_transformer import CELLS, GRID, TOKENS_PER_FRAME, Block, CausalSelfAttention, LayerCache
from worldmodel.training.token_losses import loss_fn, next_frame_logits

K, D, B, L, DM, MAXF = 16, 4, 3, 4, 32, 5  # L frames read <= MAXF


def differs(x, y, tol=1e-5):
    """A real difference, not float summation-order noise. Empty slices never differ."""
    return x.numel() > 0 and (x - y).abs().max().item() > tol


def make(mode="codebook", dropout=0.0, seed=0, max_frames=MAXF, big=True):
    """big: weights 10x the 0.02 init, so a wrong dependency isn't hidden by near-uniform logits."""
    torch.manual_seed(seed)
    m = ParallelTokenTransformer(torch.randn(K, D), d_model=DM, n_layers=2, n_heads=4, dropout=dropout,
                                 max_frames=max_frames, input_mode=mode)
    if big:
        with torch.no_grad():
            for name, p in m.named_parameters():
                if p.dim() > 1:
                    p.mul_(10)
    return m.eval()


def batch(n=L, seed=0):
    """n frames and the n actions taken in them."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, n, GRID, GRID), generator=g), torch.randint(5, (B, n), generator=g)


def bump_cell(tokens, frame, cell):
    t = tokens.clone()
    i, j = divmod(cell, GRID)
    t[:, frame, i, j] = (t[:, frame, i, j] + 1) % K
    return t


def flat(logits):
    return logits.reshape(*logits.shape[:2], CELLS, K)


# ---- 1. the mask ---------------------------------------------------------------------------------


def test_mask_matches_the_definition():
    F = 3
    mask = frame_causal_mask(F)
    assert mask.dtype == torch.bool and mask.shape == (65 * F, 65 * F)
    want = torch.tensor([[j // 65 <= i // 65 for j in range(65 * F)] for i in range(65 * F)])
    assert torch.equal(mask, want)


# ---- 2. attn_mask in the attention and the block -------------------------------------------------


@pytest.mark.parametrize("layer", [CausalSelfAttention, Block])
def test_no_mask_is_still_causal_by_token(layer):
    torch.manual_seed(0)
    m = layer(DM, 4).eval()
    x = torch.randn(2, 10, DM)
    torch.testing.assert_close(m(x, attn_mask=None), m(x))
    lower = torch.ones(10, 10, dtype=torch.bool).tril()
    torch.testing.assert_close(m(x, attn_mask=lower), m(x))


@pytest.mark.parametrize("layer", [CausalSelfAttention, Block])
def test_mask_replaces_the_causal_mask(layer):
    """Token 2 may see token 7 (later), and token 9 may not see token 0 (earlier)."""
    torch.manual_seed(0)
    m = layer(DM, 4).eval()
    x = torch.randn(2, 10, DM)
    mask = torch.eye(10, dtype=torch.bool)
    mask[2, 7] = True
    x7, x0 = x.clone(), x.clone()
    x7[:, 7] += torch.randn(DM)
    x0[:, 0] += torch.randn(DM)
    base = m(x, attn_mask=mask)
    assert differs(base[:, 2], m(x7, attn_mask=mask)[:, 2]), "token 2 is allowed to see token 7"
    assert not differs(base[:, 9], m(x0, attn_mask=mask)[:, 9]), "token 9 is not allowed to see token 0"


@pytest.mark.parametrize("layer", [CausalSelfAttention, Block])
def test_mask_with_cache_is_rejected(layer):
    with pytest.raises(ValueError):
        layer(DM, 4).eval()(torch.randn(2, 3, DM), cache=LayerCache(3), attn_mask=torch.ones(3, 3, dtype=torch.bool))


# ---- 3. forward ----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_shapes(mode):
    m = make(mode)
    for n in (1, L, MAXF):
        logits = m(*batch(n))
        assert logits.shape == (B, n, GRID, GRID, K) and logits.dtype == torch.float32


def test_bad_lengths():
    m = make()
    with pytest.raises(ValueError):
        m(*batch(MAXF + 1))
    tokens, a = batch()
    with pytest.raises(ValueError):
        m(tokens, a[:, :-1])  # the raster model's convention: one more frame than actions


@pytest.mark.parametrize("frame,cell", [(0, 0), (1, 37), (2, 63), (L - 1, 10)])
def test_causal_by_frame(frame, cell):
    """Changing a cell of frame f moves EVERY cell predicted from frame f on (also cells before it in raster
    order), and nothing predicted from earlier frames."""
    m = make()
    tokens, a = batch()
    base, out = flat(m(tokens, a)), flat(m(bump_cell(tokens, frame, cell), a))
    assert not differs(base[:, :frame], out[:, :frame]), "a prediction saw a later frame"
    for t in range(frame, L):
        moved = (base[:, t] - out[:, t]).abs().amax(dim=(0, 2)) > 1e-5
        assert moved.all(), f"frame {t + 1}: cells {(~moved).nonzero().flatten().tolist()} don't see frame {frame}"


@pytest.mark.parametrize("t", [0, 2, L - 1])
def test_action_conditioning(t):
    """Action t leads to frame t+1: every cell of that prediction sees it, earlier predictions don't."""
    m = make()
    tokens, a = batch()
    a2 = a.clone()
    a2[:, t] = (a2[:, t] + 1) % 5
    base, out = flat(m(tokens, a)), flat(m(tokens, a2))
    assert not differs(base[:, :t], out[:, :t]), "a prediction saw a later action"
    moved = (base[:, t] - out[:, t]).abs().amax(dim=(0, 2)) > 1e-5
    assert moved.all(), "every cell of frame t+1 must see action t"


def test_each_output_is_read_at_its_own_cell():
    """Without blocks, an output only knows its own token: logits[t, c] must depend on frame t's cell c and
    on nothing else. A shifted slice, or a mixed-up reshape, reads another cell."""
    m = make()
    m.blocks = nn.ModuleList()
    tokens, a = batch()
    base = flat(m(tokens, a))
    for frame, cell in [(0, 0), (1, 1), (2, 37), (L - 1, 63)]:
        moved = (base - flat(m(bump_cell(tokens, frame, cell), a))).abs().amax(dim=(0, 3)) > 1e-6
        assert moved.nonzero().tolist() == [[frame, cell]]


def test_prefix_consistency():
    m = make()
    tokens, a = batch()
    full = m(tokens, a)
    for n in (1, 2, L - 1):
        torch.testing.assert_close(m(tokens[:, :n], a[:, :n]), full[:, :n], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ["codebook", "learned"])
def test_every_parameter_gets_gradient(mode):
    m = make(mode, big=False).train()
    tokens, a = batch(MAXF + 1)
    loss, _ = loss_fn(m, tokens, a[:, :-1])
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, f"parameters with no gradient (unused?): {dead}"
    assert m.cell_emb.weight.grad.abs().sum(1).gt(0).all() and m.time_emb.weight.grad.abs().sum(1).gt(0).all()


def test_dropout_only_in_training():
    m = make(dropout=0.5)
    tokens, a = batch()
    torch.testing.assert_close(m(tokens, a), m(tokens, a))
    m.train()
    assert differs(m(tokens, a), m(tokens, a))


def test_loss_never_shows_the_model_its_target():
    """next_frame_logits gets L+1 frames; the last one is only a target."""
    m = make()
    tokens, a = batch(L + 1)
    a = a[:, :L]
    base = next_frame_logits(m, tokens, a)
    assert base.shape == (B, L, GRID, GRID, K)
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % K
    torch.testing.assert_close(next_frame_logits(m, changed, a), base)


def test_learns_to_copy():
    """Fresh random frames every step, target = the same frame again. Can't be memorized: the outputs have
    to line up with the cells they predict. Calibration: the reference reaches 1.00 by step 50 on 5 seeds."""
    torch.manual_seed(0)
    m = ParallelTokenTransformer(torch.randn(K, D), d_model=64, n_layers=1, n_heads=4, dropout=0.0, max_frames=2)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(150):
        x = torch.randint(K, (8, 1, GRID, GRID), generator=g).expand(-1, 3, -1, -1)
        loss, logits = loss_fn(m, x, torch.randint(5, (8, 2), generator=g))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (logits.argmax(-1) == x[:, 1:]).float().mean().item()
    assert acc > 0.95, f"copy accuracy {acc:.3f} after 150 steps (chance {1 / K:.3f})"


# ---- 4. rollout ----------------------------------------------------------------------------------


class Fake(nn.Module):
    """Predicts token = last action + 3 * (sum of the window's first cells) + window length, mod K, at the last
    position only; every earlier position predicts a wrong constant. Records what it was given."""

    max_frames = 4

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, tokens, actions):
        assert tokens.shape[1] == actions.shape[1] <= self.max_frames
        self.calls.append((tokens.clone(), actions.clone()))
        ids = torch.zeros_like(tokens)
        ids[:, -1] = ((actions[:, -1] + 3 * tokens[:, :, 0, 0].sum(1) + tokens.shape[1]) % K)[:, None, None]
        return nn.functional.one_hot(ids, K).float()


@pytest.mark.parametrize("C", [1, 2, 4, 6])
def test_rollout_windows(C):
    """Step h reads the newest min(C + h, max_frames) frames, its own predictions included, and the actions
    taken in exactly those frames."""
    H, m = 7, Fake()
    context, _ = batch(C)
    actions = torch.randint(5, (B, C - 1 + H), generator=torch.Generator().manual_seed(1))
    out = imagine_parallel(m, context, actions)
    assert out.shape == (B, H, GRID, GRID) and out.dtype == torch.int64
    assert len(m.calls) == H, "one forward pass per frame"
    seq = torch.cat([context, out], dim=1)
    for h, (x, a) in enumerate(m.calls):
        end = C + h
        start = max(0, end - m.max_frames)
        assert torch.equal(x, seq[:, start:end]), f"step {h}: wrong frames"
        assert torch.equal(a, actions[:, start:end]), f"step {h}: wrong actions"
        want = (a[:, -1] + 3 * x[:, :, 0, 0].sum(1) + x.shape[1]) % K
        assert torch.equal(out[:, h], want[:, None, None].expand(B, GRID, GRID)), f"step {h}: wrong output used"


def test_rollout_with_the_real_model():
    m = make()
    context, _ = batch(3)
    actions = torch.randint(5, (B, 2 + 4), generator=torch.Generator().manual_seed(1))
    before = context.clone()
    out = imagine_parallel(m, context, actions)
    assert torch.equal(context, before), "the caller's context must not change"
    assert torch.equal(out[:, 0], m(context, actions[:, :3])[:, -1].argmax(-1))
    assert not out.requires_grad
    assert torch.equal(imagine_any(m, context, actions), out)
    with pytest.raises(ValueError):
        imagine_any(m, context, actions, temperature=1.0)


# ---- plumbing ------------------------------------------------------------------------------------


def test_training_config_builds_the_model():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_token_model", root / "scripts/train_token_model.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    new = script.load_config(script.TokenTrainConfig, root / "configs/token_transformer_parallel.yaml", [])
    old = script.load_config(script.TokenTrainConfig, root / "configs/token_transformer.yaml", [])
    script.check_transformer_config(new)
    assert {k for k in vars(new) if getattr(new, k) != getattr(old, k)} == {
        "name", "model", "max_frames", "rollout_eval", "rollout_every_nth"}
    new.window = 9
    with pytest.raises(ValueError):
        script.check_transformer_config(new)
    assert TOKENS_PER_FRAME == 65
