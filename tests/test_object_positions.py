"""Spec for `object_positions` in worldmodel/eval/recon.py. Fails until you implement it."""

import math

import numpy as np
import torch

from worldmodel.env.physics import PhysicsConfig, State
from worldmodel.env.render import render
from worldmodel.eval.recon import PALETTE, object_positions


def blank(n=1, size=16):
    return PALETTE[0].view(1, 3, 1, 1).expand(n, 3, size, size).clone()


def paint(img, frame, cls, rows, cols):
    img[frame, :, rows, cols] = PALETTE[cls].view(3, 1, 1)
    return img


def test_shape_dtype_and_order():
    img = paint(paint(blank(2), 0, 1, slice(0, 2), slice(0, 2)), 0, 2, slice(10, 12), slice(10, 12))
    pos = object_positions(img)
    assert pos.shape == (2, 2, 2) and pos.dtype == torch.float32
    torch.testing.assert_close(pos[0, 0], torch.tensor([1.0, 1.0]))  # agent first
    torch.testing.assert_close(pos[0, 1], torch.tensor([11.0, 11.0]))  # then ball


def test_centre_offset_and_axes_by_hand():
    # Agent: rows 2..3, cols 4..9 -> mean col 6.5, mean row 2.5 -> state (7.0, 3.0).
    # Forgetting the +0.5 gives (6.5, 2.5); swapping axes gives (3.0, 7.0).
    img = paint(blank(), 0, 1, slice(2, 4), slice(4, 10))
    torch.testing.assert_close(object_positions(img)[0, 0], torch.tensor([7.0, 3.0]))


def test_missing_object_is_nan_and_the_other_still_measured():
    img = paint(blank(2), 0, 2, slice(5, 8), slice(5, 8))  # frame 0: ball only; frame 1: empty
    pos = object_positions(img)
    assert torch.isnan(pos[0, 0]).all() and torch.isnan(pos[1]).all()
    torch.testing.assert_close(pos[0, 1], torch.tensor([6.5, 6.5]))  # rows/cols 5..7 -> 6 + 0.5


def test_real_renders_land_on_the_true_state():
    # Rendered (not reconstructed) frames: the only error left is the disc's pixelation, measured
    # over 5000 renders at mean 0.09 / 0.11 px, max 0.28 px (agent / ball). Without the +0.5 offset
    # the error is never below 0.48 px.
    cfg = PhysicsConfig()
    rng = np.random.default_rng(0)
    imgs, truth = [], []
    while len(imgs) < 200:
        a = rng.uniform(cfg.agent_radius, cfg.arena_size - cfg.agent_radius, 2)
        b = rng.uniform(cfg.ball_radius, cfg.arena_size - cfg.ball_radius, 2)
        if np.linalg.norm(a - b) < cfg.agent_radius + cfg.ball_radius + 1:  # overlap hides ball pixels
            continue
        s = State(agent_pos=a, agent_vel=np.zeros(2), ball_pos=b, ball_vel=np.zeros(2))
        imgs.append(render(s, cfg))
        truth.append([a, b])
    img = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255
    err = (object_positions(img) - torch.tensor(np.array(truth), dtype=torch.float32)).norm(dim=-1)
    assert err.max() < 0.35, f"max error {err.max():.3f} px: check the +0.5 offset and x = column"
    assert err.mean() < 0.15


def test_works_on_decoder_like_noise():
    # Slightly off-palette colours (as a decoder produces) still snap to the right object.
    img = paint(blank(), 0, 1, slice(2, 4), slice(4, 10)) + 0.03 * torch.randn(1, 3, 16, 16,
                                                                              generator=torch.Generator().manual_seed(0))
    pos = object_positions(img.clamp(0, 1))
    torch.testing.assert_close(pos[0, 0], torch.tensor([7.0, 3.0]))
    assert torch.isnan(pos[0, 1]).all() and not math.isnan(pos[0, 0, 0].item())
