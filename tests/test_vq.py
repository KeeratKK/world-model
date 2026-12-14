"""Spec for worldmodel/models/vq.py, the VQ parts of worldmodel/training/tokenizer_losses.py, and
worldmodel/eval/codebook.py. Fails until you implement them.
"""

import math

import pytest
import torch

from worldmodel.data import collect_episode
from worldmodel.eval.codebook import code_usage
from worldmodel.eval.recon import object_metrics
from worldmodel.models.autoencoder import preprocess, to_image
from worldmodel.models.vq import VQVAE, VectorQuantizer
from worldmodel.training.tokenizer_losses import vqvae_loss, vqvae_train_step


def brute_force_nearest(z_e, codebook):
    """Reference lookup with explicit loops over cells: (B, D, H, W), (K, D) -> (B, H, W)."""
    B, D, H, W = z_e.shape
    idx = torch.empty(B, H, W, dtype=torch.long)
    for b in range(B):
        for h in range(H):
            for w in range(W):
                idx[b, h, w] = ((codebook - z_e[b, :, h, w]) ** 2).sum(1).argmin()
    return idx


@pytest.fixture(scope="module")
def real_frames():
    ep = collect_episode(seed=3, num_steps=150)
    frames = ep.frames[::10][:16].transpose(0, 3, 1, 2)
    return torch.tensor(frames.copy(), dtype=torch.float32) / 255


# --- VectorQuantizer: the lookup ---


def test_quantizer_shapes_and_types():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=32, code_dim=8)
    assert isinstance(vq.codebook, torch.nn.Embedding) and vq.codebook.weight.shape == (32, 8)
    z_q, idx, losses = vq(torch.randn(3, 8, 5, 4))
    assert z_q.shape == (3, 8, 5, 4)
    assert idx.shape == (3, 5, 4) and idx.dtype == torch.long
    assert idx.min() >= 0 and idx.max() < 32
    assert set(losses) == {"codebook", "commitment"}
    assert all(v.dim() == 0 for v in losses.values())


def test_lookup_matches_brute_force():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=50, code_dim=6)
    z_e = torch.randn(4, 6, 3, 5)
    _, idx, _ = vq(z_e)
    torch.testing.assert_close(idx, brute_force_nearest(z_e, vq.codebook.weight.detach()))


def test_every_cell_maps_to_its_own_code():
    """Each cell holds a (slightly noisy) copy of a known code: catches permute/reshape bugs."""
    torch.manual_seed(0)
    K, D, B, H, W = 40, 16, 3, 8, 8
    vq = VectorQuantizer(num_codes=K, code_dim=D)
    with torch.no_grad():
        vq.codebook.weight.copy_(torch.randn(K, D) * 3)  # well separated
    target = torch.randint(K, (B, H, W))
    z_e = vq.codebook.weight.detach()[target].permute(0, 3, 1, 2) + 0.01 * torch.randn(B, D, H, W)
    z_q, idx, _ = vq(z_e)
    torch.testing.assert_close(idx, target)
    # The forward VALUE is exactly the codebook vector, not z_e.
    torch.testing.assert_close(z_q, vq.codebook.weight.detach()[target].permute(0, 3, 1, 2))


def test_embed_returns_the_codebook_vectors_in_grid_layout():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=20, code_dim=5)
    z_q, idx, _ = vq(torch.randn(2, 5, 4, 3))
    emb = vq.embed(idx)
    assert emb.shape == (2, 5, 4, 3)
    torch.testing.assert_close(emb, z_q.detach())


# --- VectorQuantizer: gradients ---


def test_straight_through_passes_the_gradient_unchanged():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=16, code_dim=4)
    z_e = torch.randn(2, 4, 3, 3, requires_grad=True)
    z_q, _, _ = vq(z_e)
    g = torch.randn_like(z_q)
    (z_q * g).sum().backward()
    torch.testing.assert_close(z_e.grad, g)


def test_loss_values_are_the_mean_squared_distance_to_the_chosen_code():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=16, code_dim=4)
    z_e = torch.randn(2, 4, 3, 3)
    _, idx, losses = vq(z_e)
    expected = ((z_e - vq.embed(idx)) ** 2).mean()
    torch.testing.assert_close(losses["codebook"].detach(), expected.detach())
    torch.testing.assert_close(losses["commitment"].detach(), expected.detach())


def test_codebook_loss_trains_only_the_codes_and_commitment_only_the_encoder():
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=16, code_dim=4)

    z_e = torch.randn(2, 4, 3, 3, requires_grad=True)
    _, _, losses = vq(z_e)
    losses["codebook"].backward()
    assert z_e.grad is None or z_e.grad.abs().sum() == 0, "codebook loss must not reach the encoder"
    assert vq.codebook.weight.grad.abs().sum() > 0

    vq.zero_grad()
    z_e = torch.randn(2, 4, 3, 3, requires_grad=True)
    _, _, losses = vq(z_e)
    losses["commitment"].backward()
    assert z_e.grad.abs().sum() > 0
    w = vq.codebook.weight.grad
    assert w is None or w.abs().sum() == 0, "commitment loss must not move the codebook"


def test_only_the_chosen_codes_get_a_gradient():
    """The mechanism behind dead codes: a code that is never nearest never moves."""
    torch.manual_seed(0)
    vq = VectorQuantizer(num_codes=64, code_dim=4)
    z_e = torch.randn(1, 4, 2, 2)  # 4 cells, so at most 4 codes chosen
    _, idx, losses = vq(z_e)
    losses["codebook"].backward()
    moved = vq.codebook.weight.grad.abs().sum(1) > 0
    assert set(moved.nonzero().flatten().tolist()) == set(idx.flatten().tolist())


# --- VQVAE ---


def test_vqvae_shapes():
    torch.manual_seed(0)
    model = VQVAE(num_codes=32, latent_dim=16, base_channels=8)
    out, idx, losses = model(torch.rand(3, 3, 64, 64))
    assert out.shape == (3, 3, 64, 64)
    assert idx.shape == (3, 8, 8) and idx.dtype == torch.long
    assert set(losses) == {"codebook", "commitment"}


def test_tokens_round_trip_matches_forward():
    """decode_indices(encode_indices(x)) is what the world model will use; it must equal forward."""
    torch.manual_seed(0)
    model = VQVAE(num_codes=32, latent_dim=16, base_channels=8).eval()
    x = torch.rand(4, 3, 64, 64)
    out, idx, _ = model(x)
    torch.testing.assert_close(model.encode_indices(x), idx)
    torch.testing.assert_close(model.decode_indices(idx), out.detach())


def test_encode_indices_and_decode_indices_need_no_gradients():
    model = VQVAE(num_codes=32, latent_dim=16, base_channels=8)
    idx = model.encode_indices(torch.rand(2, 3, 64, 64))
    assert not model.decode_indices(idx).requires_grad


# --- loss and training step ---


def test_vqvae_loss_combines_the_terms_with_beta_on_commitment_only():
    x = torch.ones(2, 3, 8, 8)
    out = torch.zeros(2, 3, 8, 8, requires_grad=True)  # recon MSE = 1 on the [-1, 1] scale
    vq_losses = {"codebook": torch.tensor(0.3), "commitment": torch.tensor(0.4)}
    total, parts = vqvae_loss(out, x, vq_losses, beta=0.5)
    assert total.dim() == 0 and total.requires_grad
    assert total.item() == pytest.approx(1.0 + 0.3 + 0.5 * 0.4)
    assert set(parts) == {"loss", "recon", "codebook", "commitment"}
    assert all(isinstance(v, float) for v in parts.values())
    assert parts["recon"] == pytest.approx(1.0) and parts["loss"] == pytest.approx(1.5)
    assert parts["commitment"] == pytest.approx(0.4), "log the UNWEIGHTED commitment term"


def test_every_parameter_gets_a_gradient(real_frames):
    """Encoder (through straight-through + commitment), codebook (codebook loss), decoder (recon)."""
    torch.manual_seed(0)
    model = VQVAE(num_codes=32, latent_dim=16, base_channels=8)
    out, _, vq_losses = model(real_frames)
    total, _ = vqvae_loss(out, real_frames, vq_losses)
    total.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient reaches {name}"


def test_train_step_returns_floats_and_changes_the_weights(real_frames):
    torch.manual_seed(0)
    model = VQVAE(num_codes=32, latent_dim=16, base_channels=8)
    before = [p.detach().clone() for p in model.parameters()]
    parts = vqvae_train_step(model, torch.optim.Adam(model.parameters(), lr=1e-3), real_frames[:4])
    assert set(parts) == {"loss", "recon", "codebook", "commitment"}
    assert all(isinstance(v, float) for v in parts.values())
    assert all(not torch.equal(b, p) for b, p in zip(before, model.parameters())), "every tensor should move"


# Calibrated on a private reference (default nn.Embedding init, beta 0.25, lr 1e-3, 8 frames):
# at step 1500, all 6 seeds tried had agent IoU >= 0.91 and ball IoU >= 0.92 (~20 s per seed on
# CPU). Note: the reference used only 3-6 of the 128 codes on every seed; the decoder memorizes 8
# frames from patterns of a few codes. So this test checks the gradient paths work end to end,
# NOT that the codebook is healthy; codebook usage is measured on the full data instead.
# If your implementation fails this, tell Claude before changing the numbers.
STEPS = 1500
MIN_IOU = 0.8


@pytest.mark.parametrize("seed", [0, 1])
def test_overfits_a_small_batch_through_the_bottleneck(real_frames, seed):
    frames = real_frames[:8]
    torch.manual_seed(seed)
    model = VQVAE(num_codes=128, latent_dim=32, base_channels=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(STEPS):
        vqvae_train_step(model, opt, frames)
    model.eval()
    with torch.no_grad():
        m = object_metrics(to_image(model(frames)[0]), frames)
    assert m["agent_iou"] > MIN_IOU and m["ball_iou"] > MIN_IOU, f"seed {seed}: {m}"


# --- code_usage ---


def test_code_usage_single_code():
    u = code_usage(torch.full((5, 8, 8), 3), num_codes=16)
    assert u == {"codes_used": 1, "usage_fraction": 1 / 16, "perplexity": pytest.approx(1.0)}
    assert isinstance(u["codes_used"], int) and isinstance(u["perplexity"], float)


def test_code_usage_uniform_codes_give_perplexity_k():
    idx = torch.arange(10).repeat(7)  # codes 0..9, 7 times each
    u = code_usage(idx, num_codes=40)
    assert u["codes_used"] == 10 and u["usage_fraction"] == pytest.approx(0.25)
    assert u["perplexity"] == pytest.approx(10.0)


def test_code_usage_known_distribution():
    """Frequencies 1/2, 1/4, 1/4: entropy 1.5 bits, so perplexity 2 ** 1.5."""
    u = code_usage(torch.tensor([[0, 0], [5, 9]]), num_codes=12)
    assert u["codes_used"] == 3
    assert u["perplexity"] == pytest.approx(2 ** 1.5)
    assert not math.isnan(u["perplexity"])
