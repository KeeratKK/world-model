"""Spec for worldmodel/models/token_generation.py. Fails until you implement it.

The main idea: the cache is only a shortcut, so every result must equal what the plain, uncached
`model(tokens, actions)` gives. That forward pass is already tested, so it serves as the reference.
"""

import pytest
import torch
from torch import nn

from worldmodel.models.token_generation import (
    LayerCache,
    generate_frame,
    imagine_transformer,
    prefill,
    sample_token,
    step,
)
from worldmodel.models.token_transformer import CausalSelfAttention, TokenTransformer

K, D, B, DM, MAXF, LAYERS = 16, 4, 3, 32, 4, 2  # at most 3 context frames


def make(seed=0):
    """Random weights, larger than the real init: predictions then depend strongly on the input, so a
    wrong position or a missing frame changes the chosen tokens."""
    torch.manual_seed(seed)
    m = TokenTransformer(torch.randn(K, D), d_model=DM, n_layers=LAYERS, n_heads=4, dropout=0.1, max_frames=MAXF)
    for mod in m.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, 0.0, 0.3)
    return m.eval()


def batch(n_frames, n_actions, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, n_frames, 8, 8), generator=g), torch.randint(5, (B, n_actions), generator=g)


@torch.no_grad()
def naive_imagine(model, context, actions, horizon):
    """Greedy generation with no cache: one full forward pass per cell."""
    frames = context.clone()
    for _ in range(horizon):
        n = min(frames.shape[1], model.max_frames - 1)
        last = frames.shape[1]
        ctx, act = frames[:, -n:], actions[:, last - n : last]
        new = torch.zeros(len(frames), 1, 8, 8, dtype=torch.long)
        for c in range(64):
            logits = model(torch.cat([ctx, new], dim=1), act)[:, -1]
            new[:, 0, c // 8, c % 8] = logits[:, c // 8, c % 8].argmax(-1)
        frames = torch.cat([frames, new], dim=1)
    return frames[:, context.shape[1] :]


# ---- the cache ----------------------------------------------------------------------------------


def test_layer_cache_appends_along_the_sequence():
    cache = LayerCache(max_len=5)
    assert cache.k is None and cache.v is None, "an empty cache has no keys yet"
    k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 5, 8)
    k1, v1 = cache.append(k[:, :, :3], v[:, :, :3])
    assert torch.equal(k1, k[:, :, :3]) and torch.equal(v1, v[:, :, :3])
    k2, v2 = cache.append(k[:, :, 3:], v[:, :, 3:])
    assert torch.equal(k2, k) and torch.equal(v2, v)
    assert torch.equal(cache.k, k) and torch.equal(cache.v, v)


def test_layer_cache_is_preallocated():
    """Written in place into one buffer per tensor: appending must not reallocate (that was the 2x
    slowdown of torch.cat, measured 2026-12-20), and must refuse to overflow."""
    cache = LayerCache(max_len=6)
    k, v = torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8)
    k1, _ = cache.append(k[:, :, :4], v[:, :, :4])
    k2, _ = cache.append(k[:, :, 4:5], v[:, :, 4:5])
    assert k1.data_ptr() == k2.data_ptr(), "the returned keys should be views of the same buffer"
    with pytest.raises(ValueError):
        cache.append(k[:, :, :2], v[:, :, :2])  # 5 + 2 > 6


def test_cached_attention_equals_full_attention():
    torch.manual_seed(0)
    attn = CausalSelfAttention(DM, 4).eval()
    x = torch.randn(2, 9, DM)
    cache = LayerCache(max_len=9)
    parts = [attn(x[:, :6], cache)] + [attn(x[:, i : i + 1], cache) for i in range(6, 9)]
    torch.testing.assert_close(torch.cat(parts, dim=1), attn(x), atol=1e-5, rtol=1e-5)


# ---- prefill and step ---------------------------------------------------------------------------


@pytest.mark.parametrize("C", [1, MAXF - 1])
@torch.no_grad()
def test_prefill_and_steps_match_the_full_forward(C):
    """Feed a fixed frame cell by cell: the logits must equal the teacher-forced ones."""
    m = make()
    tokens, a = batch(C + 1, C)
    want = m(tokens, a)[:, -1].reshape(B, 64, K)
    new = tokens[:, -1].reshape(B, 64)

    logits, caches = prefill(m, tokens[:, :C], a)
    assert logits.shape == (B, K) and len(caches) == LAYERS
    assert caches[0].k.shape[2] == 65 * C, "k is the FILLED part of the buffer"
    got = [logits]
    for c in range(63):
        got.append(step(m, new[:, c], c, C, caches))
    torch.testing.assert_close(torch.stack(got, dim=1), want, atol=1e-4, rtol=1e-4)
    assert caches[0].k.shape[2] == 65 * C + 63


def test_prefill_rejects_too_much_context():
    tokens, a = batch(MAXF, MAXF)
    with pytest.raises(ValueError):
        prefill(make(), tokens, a)


# ---- choosing a token ---------------------------------------------------------------------------


def test_sample_token_greedy():
    logits = torch.randn(50, K)
    out = sample_token(logits, 0.0)
    assert out.shape == (50,) and out.dtype == torch.int64
    assert torch.equal(out, logits.argmax(-1))


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_sample_token_frequencies(temperature):
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    n = 40000
    out = sample_token(logits.expand(n, 4), temperature, torch.Generator().manual_seed(0))
    freq = torch.bincount(out, minlength=4) / n
    torch.testing.assert_close(freq, torch.softmax(logits / temperature, -1), atol=0.015, rtol=0.0)


def test_sample_token_rejects_negative_temperature():
    with pytest.raises(ValueError):
        sample_token(torch.randn(2, K), -1.0)


# ---- whole frames and rollouts ------------------------------------------------------------------


def test_generate_frame_matches_naive():
    m = make()
    context, a = batch(MAXF - 1, MAXF - 1)
    out = generate_frame(m, context, a)
    assert out.shape == (B, 8, 8) and out.dtype == torch.int64
    assert torch.equal(out, naive_imagine(m, context, a, 1)[:, 0])


@pytest.mark.parametrize("C", [1, MAXF - 1, MAXF + 1])
def test_imagine_matches_naive(C):
    """Long enough for the window to slide (and, with C = 1, to fill up first)."""
    m = make()
    H = 5
    context, a = batch(C, C - 1 + H)
    before = context.clone()
    out = imagine_transformer(m, context, a)
    assert out.shape == (B, H, 8, 8) and out.dtype == torch.int64
    want = naive_imagine(m, context, a, H)
    assert len(want.unique()) > 3, "the test model should produce varied tokens"
    assert torch.equal(out, want)
    assert torch.equal(context, before), "don't modify the caller's context"


def test_generation_uses_the_cache():
    """One pass over the context, then one token at a time."""
    m = make()
    lengths = []
    m.blocks[0].register_forward_pre_hook(lambda mod, args: lengths.append(args[0].shape[1]))
    C = MAXF - 1
    context, a = batch(C, C)
    generate_frame(m, context, a)
    assert lengths == [65 * C] + [1] * 63


def test_sampling_is_seeded():
    m = make()
    context, a = batch(2, 3)

    def run(seed):
        return imagine_transformer(m, context, a, temperature=1.0, generator=torch.Generator().manual_seed(seed))

    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1))


def test_no_gradients():
    m = make()
    context, a = batch(2, 2)
    generate_frame(m, context, a)
    assert all(p.grad is None and p.requires_grad for p in m.parameters())


# ---- nucleus (top-p) sampling -------------------------------------------------------------------
# Rule: apply the temperature, then keep the SMALLEST set of most likely codes whose total probability
# reaches top_p (the code that crosses the threshold is kept), renormalize, sample. top_p = 1 keeps
# every code (plain sampling); temperature 0 is argmax whatever top_p is.


def nucleus_freq(logits, temperature, top_p, n=40000, seed=0):
    out = sample_token(logits.expand(n, len(logits)), temperature, torch.Generator().manual_seed(seed), top_p=top_p)
    return torch.bincount(out, minlength=len(logits)) / n


@pytest.mark.parametrize(
    "temperature,top_p,want",
    [
        # softmax([2, 1, 0, -1]) = [0.644, 0.237, 0.087, 0.032]; cumulative 0.644, 0.881 -> keep 2
        (1.0, 0.85, [0.731, 0.269, 0.0, 0.0]),
        # cumulative 0.644 >= 0.6 -> only the top code
        (1.0, 0.6, [1.0, 0.0, 0.0, 0.0]),
        # temperature FIRST: softmax([1, .5, 0, -.5]) = [0.475, 0.288, 0.175, 0.106]; cumulative .764, .939 -> keep 3
        (2.0, 0.85, [0.506, 0.307, 0.186, 0.0]),
    ],
)
def test_top_p_frequencies(temperature, top_p, want):
    freq = nucleus_freq(torch.tensor([2.0, 1.0, 0.0, -1.0]), temperature, top_p)
    torch.testing.assert_close(freq, torch.tensor(want), atol=0.015, rtol=0.0)


def test_top_p_one_is_plain_sampling():
    logits = torch.randn(200, K)
    a = sample_token(logits, 1.0, torch.Generator().manual_seed(3))
    b = sample_token(logits, 1.0, torch.Generator().manual_seed(3), top_p=1.0)
    assert torch.equal(a, b), "top_p=1.0 must give exactly the plain sampling result"


def test_top_p_is_per_row():
    """Each row gets its own nucleus: a peaked row keeps one code, a flat row keeps all of them."""
    peaked = torch.tensor([10.0, 0.0, 0.0, 0.0])
    flat = torch.zeros(4)
    logits = torch.stack([peaked, flat]).repeat(20000, 1)
    out = sample_token(logits, 1.0, torch.Generator().manual_seed(0), top_p=0.9).reshape(20000, 2)
    assert (out[:, 0] == 0).all()
    torch.testing.assert_close(torch.bincount(out[:, 1], minlength=4) / 20000, torch.full((4,), 0.25), atol=0.015, rtol=0)


def test_top_p_ignored_when_greedy():
    logits = torch.randn(50, K)
    assert torch.equal(sample_token(logits, 0.0, top_p=0.5), logits.argmax(-1))


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.5])
def test_top_p_rejects_bad_values(top_p):
    with pytest.raises(ValueError):
        sample_token(torch.randn(2, K), 1.0, top_p=top_p)


def test_tiny_top_p_rollout_is_greedy():
    """With a nucleus of one code everywhere, sampling IS greedy: checks top_p reaches every cell."""
    m = make()
    context, a = batch(2, 4)
    g = torch.Generator().manual_seed(0)
    torch.testing.assert_close(imagine_transformer(m, context, a, temperature=1.0, generator=g, top_p=1e-6),
                               imagine_transformer(m, context, a))
