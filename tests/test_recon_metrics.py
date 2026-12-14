"""Spec for worldmodel/eval/recon.py. Fails until you implement it.

Uses synthetic frames with hand-placed squares, so every expected number can be worked out by hand.
"""

import math

import pytest
import torch

from worldmodel.data import collect_episode
from worldmodel.eval.recon import OBJECTS, PALETTE, object_metrics, palette_classes

KEYS = {f"{name}_{m}" for name in OBJECTS for m in ["iou", "pos_err_px", "missing"]}


def blank(batch=1, size=16):
    """Frames of pure background colour, (B, 3, size, size) in [0, 1]."""
    return PALETTE[0].view(1, 3, 1, 1).expand(batch, 3, size, size).clone()


def paint(img, frame, cls, rows, cols):
    """Fill img[frame] at rows x cols (slices) with the colour of class `cls`, in place."""
    img[frame, :, rows, cols] = PALETTE[cls].view(3, 1, 1)
    return img


# --- palette_classes ---


def test_palette_classes_on_exact_colours():
    img = blank(2)
    paint(img, 0, 1, slice(2, 5), slice(3, 7))  # agent: 3 x 4 = 12 px
    paint(img, 1, 2, slice(0, 2), slice(0, 2))  # ball: 2 x 2 = 4 px
    cls = palette_classes(img)
    assert cls.shape == (2, 16, 16) and cls.dtype == torch.long
    assert (cls[0] == 1).sum() == 12 and (cls[0] == 2).sum() == 0
    assert (cls[1] == 2).sum() == 4 and (cls[1] == 1).sum() == 0
    assert cls[0, 2, 3] == 1 and cls[1, 0, 0] == 2 and cls[0, 0, 0] == 0


def test_palette_classes_tolerates_small_reconstruction_noise():
    torch.manual_seed(0)
    img = blank(1)
    paint(img, 0, 1, slice(0, 8), slice(0, 8))
    paint(img, 0, 2, slice(8, 16), slice(8, 16))
    noisy = (img + 0.05 * torch.randn_like(img)).clamp(0, 1)
    torch.testing.assert_close(palette_classes(noisy), palette_classes(img))


def test_palette_classes_on_real_frames_counts_both_objects():
    ep = collect_episode(seed=3, num_steps=20)
    img = torch.tensor(ep.frames.transpose(0, 3, 1, 2).copy(), dtype=torch.float32) / 255
    cls = palette_classes(img)
    # Exact palette colours, so every pixel is one of the 3 classes and both objects are visible.
    assert set(cls.unique().tolist()) == {0, 1, 2}
    assert ((cls == 1).sum((1, 2)) > 0).all() and ((cls == 2).sum((1, 2)) > 0).all()


# --- object_metrics ---


def test_perfect_reconstruction():
    img = blank(3)
    for f in range(3):
        paint(img, f, 1, slice(f, f + 4), slice(2, 6))
        paint(img, f, 2, slice(10, 13), slice(f + 5, f + 8))
    m = object_metrics(img.clone(), img)
    assert set(m) == KEYS
    assert all(isinstance(v, float) for v in m.values())
    for name in OBJECTS:
        assert m[f"{name}_iou"] == pytest.approx(1.0)
        assert m[f"{name}_pos_err_px"] == pytest.approx(0.0)
        assert m[f"{name}_missing"] == pytest.approx(0.0)


def test_shifted_object_gives_known_iou_and_centroid_error():
    """A 4x4 agent shifted 3 px right: overlap 4x1 = 4 px, union 4x7 = 28 px, centroid off by 3."""
    true = paint(blank(), 0, 1, slice(4, 8), slice(2, 6))
    recon = paint(blank(), 0, 1, slice(4, 8), slice(5, 9))
    m = object_metrics(recon, true)
    assert m["agent_iou"] == pytest.approx(4 / 28)
    assert m["agent_pos_err_px"] == pytest.approx(3.0)
    assert m["agent_missing"] == pytest.approx(0.0)


def test_centroid_error_is_euclidean_and_uses_x_col_y_row():
    """Shift 3 columns and 4 rows: distance 5 (a 3-4-5 triangle)."""
    true = paint(blank(), 0, 2, slice(1, 3), slice(1, 3))
    recon = paint(blank(), 0, 2, slice(5, 7), slice(4, 6))
    assert object_metrics(recon, true)["ball_pos_err_px"] == pytest.approx(5.0)


def test_vanished_object_counts_as_missing_not_as_a_position_error():
    true = blank(2)
    paint(true, 0, 2, slice(2, 5), slice(2, 5))
    paint(true, 1, 2, slice(8, 11), slice(8, 11))
    recon = true.clone()
    recon[1] = blank()[0]  # the ball is gone in frame 1 only
    m = object_metrics(recon, true)
    assert m["ball_missing"] == pytest.approx(0.5)
    assert m["ball_iou"] == pytest.approx(0.5)  # mean of 1 (frame 0) and 0 (frame 1)
    assert m["ball_pos_err_px"] == pytest.approx(0.0)  # only frame 0 has both masks


def test_nan_when_no_frame_qualifies():
    true = paint(blank(), 0, 2, slice(2, 5), slice(2, 5))
    m = object_metrics(blank(), true)  # ball vanished in the only frame; no agent anywhere
    assert m["ball_missing"] == pytest.approx(1.0) and m["ball_iou"] == pytest.approx(0.0)
    assert math.isnan(m["ball_pos_err_px"])
    assert all(math.isnan(m[f"agent_{k}"]) for k in ["iou", "pos_err_px", "missing"])


def test_frames_without_the_object_are_skipped():
    """A spurious ball in a frame whose truth has no ball must not drag the averages down."""
    true = blank(2)
    paint(true, 0, 2, slice(2, 5), slice(2, 5))
    recon = true.clone()
    paint(recon, 1, 2, slice(8, 11), slice(8, 11))  # hallucinated ball in frame 1
    m = object_metrics(recon, true)
    assert m["ball_iou"] == pytest.approx(1.0) and m["ball_missing"] == pytest.approx(0.0)


def test_iou_is_a_mean_over_frames_not_a_pooled_ratio():
    """Frame 0: big object, perfect. Frame 1: small object, IoU 0.5. Mean 0.75, not pooled ~0.97."""
    true = blank(2)
    paint(true, 0, 1, slice(0, 8), slice(0, 8))  # 64 px
    paint(true, 1, 1, slice(0, 2), slice(0, 2))  # 4 px
    recon = true.clone()
    recon[1] = blank()[0]
    paint(recon, 1, 1, slice(0, 2), slice(0, 1))  # 2 of the 4 px, nothing extra
    assert object_metrics(recon, true)["agent_iou"] == pytest.approx(0.75)
