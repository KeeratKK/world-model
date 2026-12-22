"""Spec for the rollout-depth labels (D50): depth_emb in TokenTransformer, `depth` in masked_corruption_loss,
and the labels imagine_transformer gives its own frames. Fails until you implement them."""

import pytest
import torch
from torch import nn

from worldmodel.models.token_generation import generate_frame, imagine_transformer, prefill, step
from worldmodel.models.token_transformer import MAX_DEPTH, TokenTransformer
from worldmodel.training.token_losses import masked_corruption_loss

K, B, F, DM = 16, 3, 9, 32


def make(depth_labels=True, big=True):
    """big: weights larger than the real init, depth_emb included, so a wrong label changes the output."""
    torch.manual_seed(0)
    m = TokenTransformer(torch.randn(K, 4), d_model=DM, n_layers=2, n_heads=4, dropout=0.0, max_frames=F,
                         depth_labels=depth_labels)
    if big:
        for mod in m.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, 0.0, 0.3)
    return m.eval()


def data(frames=F, n_actions=F - 1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(K, (B, frames, 8, 8), generator=g), torch.randint(5, (B, n_actions), generator=g)


def labels(seed=0):
    d = torch.randint(MAX_DEPTH + 1, (B, F), generator=torch.Generator().manual_seed(seed))
    d[:, -1] = 0
    return d


# ---- the embedding ------------------------------------------------------------------------------


def test_starts_at_zero_and_changes_nothing():
    m, plain = make(big=False), make(depth_labels=False, big=False)
    assert m.depth_emb.weight.shape == (MAX_DEPTH + 1, DM) and (m.depth_emb.weight == 0).all()
    assert not hasattr(plain, "depth_emb")
    missing, unexpected = m.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["depth_emb.weight"] and not unexpected
    tokens, a = data()
    assert torch.equal(m(tokens, a, labels()), plain(tokens, a)), "a zero embedding must not change the model"


def test_embedding_is_added_to_the_cells_of_its_own_frame_only():
    m = make()
    tokens, a = data()
    seen = []
    m.blocks[0].register_forward_pre_hook(lambda mod, args: seen.append(args[0].clone()))
    d = labels()
    with torch.no_grad():
        m(tokens, a, d)
        m.depth_emb.weight.zero_()
        want = make().depth_emb.weight[d]  # (B, F, DM)
        m(tokens, a, d)
    diff = seen[0] - seen[1]  # what depth_emb added, (B, 65*8 + 64, DM)
    for t in range(F):
        cells = diff[:, 65 * t : 65 * t + 64]
        torch.testing.assert_close(cells, want[:, t : t + 1].expand_as(cells), atol=1e-5, rtol=1e-5)
        if t < F - 1:
            assert diff[:, 65 * t + 64].abs().max() < 1e-6, "action tokens get no depth label"


def test_no_labels_means_all_true():
    m = make()
    tokens, a = data()
    torch.testing.assert_close(m(tokens, a), m(tokens, a, torch.zeros(B, F, dtype=torch.long)))


def test_labels_without_an_embedding_are_rejected():
    tokens, a = data()
    with pytest.raises(ValueError):
        make(depth_labels=False)(tokens, a, labels())


# ---- the loss -----------------------------------------------------------------------------------


@pytest.mark.parametrize("deep", [False, True])
def test_loss_counts_exactly_the_frames_labelled_true(deep):
    """deep: labels reach further back than the corruption, so some TRUE frames are left out too."""
    m = make()
    tokens, a = data()
    repl, n_corrupt = (tokens + 1) % K, torch.tensor([0, 2, 5])
    n_label = torch.tensor([0, 6, 7]) if deep else n_corrupt
    d = torch.zeros(B, F, dtype=torch.long)
    for b in range(B):
        for j in range(int(n_label[b])):
            d[b, F - 1 - int(n_label[b]) + j] = min(j + 1, MAX_DEPTH)
    calls = []
    m.register_forward_hook(lambda mod, args, kwargs, out: calls.append((args, kwargs)), with_kwargs=True)
    loss, logits = masked_corruption_loss(m, tokens, repl, n_corrupt, a, depth=d)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert torch.equal(args[2] if len(args) > 2 else kwargs["depth"], d), "the model must see the labels"
    for b in range(B):
        for t in range(F):
            corrupted = F - 1 - int(n_corrupt[b]) <= t <= F - 2
            assert torch.equal(args[0][b, t], (repl if corrupted else tokens)[b, t]), "inputs follow m, not the labels"
    logp = torch.log_softmax(logits, -1)
    cells = [logp[b, t - 1].gather(-1, tokens[b, t][..., None]) for b in range(B) for t in range(1, F) if d[b, t] == 0]
    torch.testing.assert_close(loss, -torch.stack(cells).mean())


# ---- generation ---------------------------------------------------------------------------------


@torch.no_grad()
def test_prefill_and_steps_match_the_full_forward_with_labels():
    m = make()
    tokens, a = data()
    d = labels()
    want = m(tokens, a, d)[:, -1].reshape(B, 64, K)
    new = tokens[:, -1].reshape(B, 64)
    logits, caches = prefill(m, tokens[:, :-1], a, depth=d[:, :-1])
    got = [logits] + [step(m, new[:, c], c, F - 1, caches) for c in range(63)]
    torch.testing.assert_close(torch.stack(got, 1), want, atol=1e-4, rtol=1e-4)


def test_generate_frame_uses_the_labels():
    m = make()
    tokens, a = data()
    d = labels()
    out = generate_frame(m, tokens[:, :-1], a, depth=d[:, :-1])
    full = torch.cat([tokens[:, :-1], out[:, None]], 1)
    assert torch.equal(m(full, a, d)[:, -1].argmax(-1), out), "greedy: every cell is the argmax given the cells before it"
    assert not torch.equal(out, generate_frame(m, tokens[:, :-1], a)), "labels should matter in this test model"


@pytest.mark.parametrize("C", [2, 8])
def test_imagine_labels_its_own_frames(C):
    """Check each generated frame against the teacher-forced pass, with labels written out by hand. H = 11 goes
    past step 9, where every context frame is generated."""
    m = make()
    H = 11
    context, a = data(C, C - 1 + H)
    out = imagine_transformer(m, context, a)
    seq = torch.cat([context, out], 1)
    depth = [0] * C + [min(j, 5) for j in range(1, H + 1)]
    for h in range(H):
        now = C + h
        lo = max(0, now - 8)
        d = torch.tensor(depth[lo:now] + [0]).expand(B, -1)
        want = m(seq[:, lo : now + 1], a[:, lo:now], d)[:, -1].argmax(-1)
        assert torch.equal(out[:, h], want), f"rollout step {h + 1}: labels should be {depth[lo:now]} + [0]"


def test_model_without_labels_still_generates():
    context, a = data(3, 4)
    assert imagine_transformer(make(depth_labels=False), context, a).shape == (B, 2, 8, 8)
