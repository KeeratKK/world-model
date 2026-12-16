"""Spec for worldmodel/eval/token_metrics.py. Fails until you implement it.

The renderer is the ground truth for object cells: every mask test is checked against which 8x8
blocks of a rendered frame actually contain object pixels.
"""

import math

import numpy as np
import pytest
import torch

from worldmodel.data import collect_episode
from worldmodel.env.physics import PhysicsConfig, State
from worldmodel.env.render import AGENT_COLOR, BALL_COLOR, render
from worldmodel.eval.token_metrics import AccuracyCounter, object_cell_masks

CFG = PhysicsConfig()


def state_vec(agent, ball):
    return torch.tensor([agent[0], agent[1], 0.0, 0.0, ball[0], ball[1], 0.0, 0.0], dtype=torch.float64)


def rendered_masks(vec: torch.Tensor) -> np.ndarray:
    """(2, 8, 8) bool from an actual rendered frame: does each 8x8 block contain agent / ball pixels."""
    v = vec.double().numpy()
    img = render(State(v[0:2], v[2:4], v[4:6], v[6:8]), CFG)
    out = []
    for color in (AGENT_COLOR, BALL_COLOR):
        px = (img == np.array(color, dtype=np.uint8)).all(axis=-1)  # (64, 64), rows = y
        out.append(px.reshape(8, 8, 8, 8).any(axis=(1, 3)))  # [cell_row, r, cell_col, c]
    return np.stack(out)


# ---- object_cell_masks ---------------------------------------------------------------------------


def test_mask_shape_and_dtype_for_any_leading_shape():
    states = torch.rand(2, 3, 8, dtype=torch.float32) * 48 + 8
    m = object_cell_masks(states)
    assert m.shape == (2, 3, 2, 8, 8) and m.dtype == torch.bool
    assert object_cell_masks(states[0, 0]).shape == (2, 8, 8)


def test_rows_are_y_and_columns_are_x():
    """Ball in the bottom-left corner: row 7, column 0. A transposed mask puts it top-right."""
    m = object_cell_masks(state_vec(agent=(40.0, 30.0), ball=(4.5, 59.5)))
    assert m[1, 7, 0] and not m[1, 0, 7]
    np.testing.assert_array_equal(m.numpy(), rendered_masks(state_vec((40.0, 30.0), (4.5, 59.5))))


def test_pixel_centre_exactly_on_the_radius_counts():
    """Ball at (20.5, 4.5), radius 4: pixel centre (24.5, 4.5) is exactly 4 away, and the renderer
    uses <=, so cell (0, 3) contains a ball pixel."""
    vec = state_vec(agent=(50.0, 50.0), ball=(20.5, 4.5))
    m = object_cell_masks(vec)
    assert m[1, 0, 3]
    np.testing.assert_array_equal(m.numpy(), rendered_masks(vec))


def test_disc_touching_a_cell_without_colouring_a_pixel_does_not_count():
    """Ball at (20.0, 4.5) reaches x = 24.0, the left edge of column 3, but the nearest pixel
    centre there (24.5, 4.5) is 4.5 away: geometric overlap says yes, the frame says no."""
    vec = state_vec(agent=(50.0, 50.0), ball=(20.0, 4.5))
    m = object_cell_masks(vec)
    assert not m[1, 0, 3]
    np.testing.assert_array_equal(m.numpy(), rendered_masks(vec))


def test_nearest_pixel_centre_not_the_clamped_coordinate():
    """Ball at (20.0, 4.52). In cell (1, 2) the nearest point is (20.0, 8.0+), 3.98 away in y with
    dx = 0, but there is no pixel centre at x = 20.0: the nearest ones are 19.5 and 20.5, which
    put the distance at 4.01 > 4. So no ball pixel in that cell. Clamping c itself says yes."""
    vec = state_vec(agent=(50.0, 50.0), ball=(20.0, 4.52))
    m = object_cell_masks(vec)
    assert not m[1, 1, 2]
    np.testing.assert_array_equal(m.numpy(), rendered_masks(vec))


def test_nearest_pixel_centre_uses_floor_not_round():
    """Ball at (20.7, 4.55). The nearest pixel column centre is 20.5 (floor + 0.5), giving distance
    sqrt(0.2^2 + 3.95^2) = 3.955 <= 4, so cell (1, 2) has a ball pixel. round + 0.5 picks 21.5
    (0.8 away) and misses it."""
    vec = state_vec(agent=(50.0, 50.0), ball=(20.7, 4.55))
    m = object_cell_masks(vec)
    assert m[1, 1, 2]
    np.testing.assert_array_equal(m.numpy(), rendered_masks(vec))


def test_masks_match_rendered_frames_on_real_trajectories():
    """Whole episodes of real dynamics (walls, floor, contacts), every frame, against the renderer.

    Union of both bodies always (the agent is drawn over the ball when they overlap); per body
    only where the discs are apart, so neither hides any of the other's pixels.
    """
    for seed in [0, 1, 2]:
        states = torch.tensor(collect_episode(seed, num_steps=200).states, dtype=torch.float64)
        masks = object_cell_masks(states)  # (201, 2, 8, 8)
        for t in range(len(states)):
            truth = rendered_masks(states[t])
            np.testing.assert_array_equal(masks[t].any(0).numpy(), truth.any(0), err_msg=f"seed {seed} t {t}")
            gap = torch.linalg.norm(states[t, 0:2] - states[t, 4:6]).item()
            if gap > CFG.agent_radius + CFG.ball_radius:
                np.testing.assert_array_equal(masks[t].numpy(), truth, err_msg=f"seed {seed} t {t}")


def test_cells_per_body_are_plausible():
    """A radius-5 disc covers 2-3 cells per axis, a radius-4 disc 1-2: between 1 and 9 cells."""
    states = torch.tensor(collect_episode(3, num_steps=200).states, dtype=torch.float64)
    counts = object_cell_masks(states).sum(dim=(-1, -2))  # (201, 2)
    assert counts.min() >= 1 and counts.max() <= 9


# ---- AccuracyCounter -----------------------------------------------------------------------------


def grids(seed=0, n=2):
    g = torch.Generator().manual_seed(seed)
    current = torch.randint(10, (n, 8, 8), generator=g)
    target = current.clone()
    target[:, :2] = torch.randint(10, 20, (n, 2, 8), generator=g)  # rows 0-1 change
    return current, target


def test_accuracy_counts_by_category():
    current, target = grids(n=1)
    obj = torch.zeros(1, 8, 8, dtype=torch.bool)
    obj[:, 0, :4] = True  # 4 object cells, all changed
    obj[:, 5, :4] = True  # 4 object cells, unchanged
    pred = target.clone()
    pred[:, 0, :3] = 0  # wrong on 3 changed object cells
    pred[:, 1, 0] = 0  # wrong on 1 changed background cell
    pred[:, 7, 7] = 99  # wrong on 1 unchanged background cell

    c = AccuracyCounter()
    c.update(pred, target, current, obj)
    s = c.summary()
    assert s["acc_all"] == pytest.approx(59 / 64)
    assert s["acc_object"] == pytest.approx(5 / 8)
    assert s["acc_changed"] == pytest.approx(12 / 16)


def test_accuracy_is_a_ratio_of_sums_not_a_mean_of_ratios():
    """Batch 1: one object cell, right. Batch 2: three object cells, all wrong. 1/4, not 1/2."""
    current, target = grids(n=1)
    c = AccuracyCounter()
    obj1 = torch.zeros(1, 8, 8, dtype=torch.bool)
    obj1[0, 4, 4] = True
    c.update(target.clone(), target, current, obj1)
    obj2 = torch.zeros(1, 8, 8, dtype=torch.bool)
    obj2[0, 4, 4:7] = True
    pred2 = target.clone()
    pred2[0, 4, 4:7] = 99
    c.update(pred2, target, current, obj2)
    assert c.summary()["acc_object"] == pytest.approx(1 / 4)


def test_copy_baseline_properties():
    """Predicting the current frame: 0 on changed cells, and acc_all = share of unchanged cells."""
    current, target = grids(n=3)
    c = AccuracyCounter()
    c.update(current, target, current, torch.ones(3, 8, 8, dtype=torch.bool))
    s = c.summary()
    assert s["acc_changed"] == 0.0
    assert s["acc_all"] == pytest.approx((target == current).float().mean().item())


def test_empty_category_is_nan():
    current = torch.zeros(1, 8, 8, dtype=torch.int64)
    c = AccuracyCounter()
    c.update(current, current, current, torch.zeros(1, 8, 8, dtype=torch.bool))
    s = c.summary()
    assert s["acc_all"] == 1.0
    assert math.isnan(s["acc_object"]) and math.isnan(s["acc_changed"])


def test_counter_stores_python_ints():
    current, target = grids()
    c = AccuracyCounter()
    c.update(target, target, current, torch.ones(2, 8, 8, dtype=torch.bool))
    for d in (c.correct, c.total):
        assert all(type(v) is int for v in d.values()), "use .item(): no tensors kept between batches"
