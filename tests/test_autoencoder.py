"""Spec for worldmodel/models/autoencoder.py and worldmodel/training/tokenizer_losses.py.

Fails until you implement them.
"""

import pytest
import torch

from worldmodel.data import collect_episode
from worldmodel.models.autoencoder import ConvAutoencoder, preprocess, to_image
from worldmodel.training.tokenizer_losses import reconstruction_loss, train_step

PALETTE = torch.tensor([[20, 20, 30], [60, 140, 255], [255, 150, 40]], dtype=torch.float32) / 255


@pytest.fixture(scope="module")
def real_frames():
    """16 real frames, float (16, 3, 64, 64) in [0, 1], spread over one episode."""
    ep = collect_episode(seed=3, num_steps=150)
    frames = ep.frames[::10][:16].transpose(0, 3, 1, 2)
    return torch.tensor(frames.copy(), dtype=torch.float32) / 255


def palette_classes(img):
    """(B, 3, H, W) image in [0, 1] -> (B, H, W) index of the nearest palette colour (0 = background)."""
    d = ((img[:, None] - PALETTE[None, :, :, None, None]) ** 2).sum(2)
    return d.argmin(1)


def object_iou(recon_img, true_img, cls):
    """Mean IoU of one object's pixels (cls 1 = agent, 2 = ball) over the frames that contain it."""
    p, t = palette_classes(recon_img) == cls, palette_classes(true_img) == cls
    inter, union = (p & t).sum((1, 2)).float(), (p | t).sum((1, 2)).float()
    has = t.sum((1, 2)) > 0
    return (inter[has] / union[has]).mean().item()


# --- scales ---


def test_preprocess_maps_unit_range_to_plus_minus_one():
    x = torch.tensor([0.0, 0.25, 0.5, 1.0])
    torch.testing.assert_close(preprocess(x), torch.tensor([-1.0, -0.5, 0.0, 1.0]))


def test_to_image_inverts_preprocess_and_clamps():
    x = torch.rand(2, 3, 4, 4)
    torch.testing.assert_close(to_image(preprocess(x)), x)
    torch.testing.assert_close(to_image(torch.tensor([-1.7, 1.3])), torch.tensor([0.0, 1.0]))


# --- model ---


def test_encode_gives_an_8x8_latent_grid():
    torch.manual_seed(0)
    for latent_dim in [16, 64]:
        model = ConvAutoencoder(latent_dim=latent_dim)
        z = model.encode(torch.rand(5, 3, 64, 64))
        assert z.shape == (5, latent_dim, 8, 8)


def test_decode_and_forward_shapes():
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_dim=32)
    assert model.decode(torch.randn(5, 32, 8, 8)).shape == (5, 3, 64, 64)
    assert model(torch.rand(5, 3, 64, 64)).shape == (5, 3, 64, 64)


def test_forward_is_decode_of_encode():
    torch.manual_seed(0)
    model = ConvAutoencoder().eval()
    x = torch.rand(4, 3, 64, 64)
    torch.testing.assert_close(model(x), model.decode(model.encode(x)))


def test_decoder_output_is_not_squashed():
    """No sigmoid/tanh/clamp at the end (D22): extreme latents must be able to leave [-1, 1]."""
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_dim=32)
    out = model.decode(100 * torch.randn(4, 32, 8, 8))
    assert out.min() < -1.0 or out.max() > 1.0, "decoder output looks squashed into [-1, 1]"


def test_samples_are_independent_in_eval_mode():
    """Sample i's output depends only on sample i (catches reshape bugs mixing the batch)."""
    torch.manual_seed(0)
    model = ConvAutoencoder().eval()
    x = torch.rand(6, 3, 64, 64)
    together = model(x)
    alone = torch.cat([model(x[i : i + 1]) for i in range(6)])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)


def test_encode_preprocesses_its_input():
    """encode() takes [0, 1] frames and rescales them to [-1, 1] before the first conv (D22).

    Watches what the first layer actually receives: the one conv whose input is the 3-channel
    64x64 frame. A first conv could learn to absorb a missing rescale, so no other test notices.
    """
    torch.manual_seed(0)
    model = ConvAutoencoder().eval()
    seen = []

    def record(module, inputs):
        if inputs[0].shape[1:] == (3, 64, 64):
            seen.append(inputs[0].detach().clone())

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            m.register_forward_pre_hook(record)

    x = torch.rand(2, 3, 64, 64)
    model.encode(x)
    assert len(seen) == 1, f"expected exactly one conv to see the raw frame, got {len(seen)}"
    torch.testing.assert_close(seen[0], preprocess(x), msg="the first conv should see preprocess(x)")


# --- loss ---


def test_loss_is_zero_for_a_perfect_reconstruction():
    x = torch.rand(2, 3, 8, 8)
    assert reconstruction_loss(preprocess(x), x).item() == pytest.approx(0.0, abs=1e-7)


def test_loss_is_mse_on_the_plus_minus_one_scale():
    """A frame of all 1.0 is all +1 on the model's scale, so an output of 0 is off by 1 everywhere."""
    x = torch.ones(2, 3, 8, 8)
    out = torch.zeros(2, 3, 8, 8)
    assert reconstruction_loss(out, x).item() == pytest.approx(1.0)
    # And 0.5 (mid-grey) is 0 on the model's scale.
    assert reconstruction_loss(out, torch.full((2, 3, 8, 8), 0.5)).item() == pytest.approx(0.0, abs=1e-7)


def test_loss_is_a_scalar_mean_not_a_sum():
    x = torch.ones(4, 3, 16, 16)
    out = torch.zeros(4, 3, 16, 16, requires_grad=True)
    loss = reconstruction_loss(out, x)
    assert loss.dim() == 0
    loss.backward()
    # d/d out of mean((out - 1)^2) = 2 (out - 1) / N
    torch.testing.assert_close(out.grad, torch.full_like(out, -2.0 / out.numel()))


def test_every_parameter_gets_a_gradient(real_frames):
    torch.manual_seed(0)
    model = ConvAutoencoder()
    reconstruction_loss(model(real_frames), real_frames).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient reaches {name}"


def test_train_step_returns_a_float_and_changes_the_weights(real_frames):
    torch.manual_seed(0)
    model = ConvAutoencoder(base_channels=8)
    before = [p.detach().clone() for p in model.parameters()]
    loss = train_step(model, torch.optim.Adam(model.parameters(), lr=1e-3), real_frames[:4])
    assert isinstance(loss, float)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


# --- learning ---


# Calibrated on a plain reference (3 stride-2 convs / 3 transposed convs, ReLU, no norm layers):
# with lr 1e-3 on 8 frames, all 8 seeds tried had both objects above IoU 0.88 by step 600.
# Training first fits the background and plateaus (a blank arena has a tiny MSE), then picks up
# the objects; the plateau length varies by seed. If your design fails this, tell Claude before
# changing the numbers: a slower escape from that plateau is worth understanding.
STEPS = 700
MIN_IOU = 0.8


@pytest.mark.parametrize("seed", [0, 1])
def test_overfits_a_small_batch_including_the_objects(real_frames, seed):
    """Memorizes 8 frames reliably (more than one seed), and not just the background.

    The objects cover only ~3% of the pixels, so a blank arena already has a tiny MSE. This test
    checks the agent and the ball separately by IoU, the same metric as runs/loss_comparison/.
    """
    frames = real_frames[:8]
    torch.manual_seed(seed)
    model = ConvAutoencoder(base_channels=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(STEPS):
        train_step(model, opt, frames)

    model.eval()
    with torch.no_grad():
        recon = to_image(model(frames))
    agent, ball = object_iou(recon, frames, 1), object_iou(recon, frames, 2)
    assert agent > MIN_IOU and ball > MIN_IOU, f"seed {seed}: agent IoU {agent:.2f}, ball IoU {ball:.2f}"
