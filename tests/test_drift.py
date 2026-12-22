"""Spec for worldmodel/eval/drift.py. Fails until you implement it."""

import warnings

import numpy as np
import pytest

from worldmodel.eval.drift import drift_components, project_error


# ---- project_error ------------------------------------------------------------------------------


def test_along_and_across_of_simple_vectors():
    d = np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, -3.0]])
    e = np.array([[0.5, 0.0], [-0.5, 0.0], [0.0, -0.7], [0.0, -1.0]])
    along, across = project_error(e, d)
    np.testing.assert_allclose(along, [0.5, -0.5, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(across, [0.0, 0.0, 0.7, 0.0], atol=1e-12)


def test_pythagoras_sign_and_scale_invariance():
    rng = np.random.default_rng(0)
    e, d = rng.normal(size=(5, 7, 2)), rng.normal(size=(5, 7, 2)) * 3
    d[np.linalg.norm(d, axis=-1) < 0.25] = [1.0, 1.0]
    along, across = project_error(e, d)
    assert along.shape == across.shape == (5, 7)
    np.testing.assert_allclose(along**2 + across**2, (e**2).sum(-1))
    assert (across >= 0).all()
    a2, c2 = project_error(e, 10 * d)
    np.testing.assert_allclose(a2, along)
    np.testing.assert_allclose(c2, across)
    a3, _ = project_error(e, -d)
    np.testing.assert_allclose(a3, -along)


def test_nan_where_direction_is_short_or_anything_is_nan():
    e = np.ones((5, 2))
    d = np.array([[0.2, 0.1], [0.0, 0.0], [np.nan, 1.0], [1.0, 0.0], [0.0, 0.3]])
    e[3, 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no divide-by-zero or invalid-value warnings
        along, across = project_error(e, d, min_norm=0.25)
    assert np.isnan(along[:4]).all() and np.isnan(across[:4]).all()
    assert along[4] == pytest.approx(1.0) and across[4] == pytest.approx(1.0)


def test_does_not_modify_its_inputs():
    e, d = np.ones((3, 2)), np.full((3, 2), 2.0)
    project_error(e, d)
    assert (e == 1).all() and (d == 2).all()


# ---- drift_components ---------------------------------------------------------------------------


def straight_line(M=2, H=6, v=(1.0, 0.5), start=(10.0, 20.0)):
    """True states: both bodies moving in straight lines (the ball twice as fast, the other way)."""
    k = np.arange(H + 1)[None, :, None]
    s = np.zeros((M, H + 1, 8))
    s[..., 0:2] = np.array(start) + k * np.array(v)
    s[..., 4:6] = np.array(start) - 2 * k * np.array(v)
    return s


def test_constant_overshoot_adds_up_in_total_and_is_constant_in_step():
    true = straight_line()
    pred = true.copy()
    k = np.arange(true.shape[1])[None, :, None]
    speed = np.hypot(1.0, 0.5)
    pred[..., 0:2] += 0.1 * k * np.array([1.0, 0.5])  # agent: 10% too fast along its motion
    out = drift_components(pred, true)
    along, across = out["agent"]["total"]
    assert along.shape == (2, 7) and np.isnan(along[:, 0]).all() and np.isnan(across[:, 0]).all()
    np.testing.assert_allclose(along[:, 1:], 0.1 * speed * np.arange(1, 7)[None].repeat(2, 0))
    np.testing.assert_allclose(across[:, 1:], 0, atol=1e-12)
    s_along, s_across = out["agent"]["step"]
    np.testing.assert_allclose(s_along[:, 1:], 0.1 * speed)
    np.testing.assert_allclose(s_across[:, 1:], 0, atol=1e-12)
    np.testing.assert_allclose(out["ball"]["total"][0][:, 1:], 0, atol=1e-12)  # the ball is exact


def test_sideways_offset_shows_up_across_and_only_once_in_step():
    true = straight_line(H=4)
    pred = true.copy()
    pred[:, 3:, 4:6] += np.array([0.5, -1.0])  # ball: shifted sideways from step 3 on (perpendicular to (-2, -1))
    out = drift_components(pred, true)
    along, across = out["ball"]["total"]
    np.testing.assert_allclose(along[:, 1:], 0, atol=1e-12)
    h = np.hypot(0.5, 1.0)
    np.testing.assert_allclose(across[:, 1:], [[0, 0, h, h]] * 2, atol=1e-12)
    s_along, s_across = out["ball"]["step"]
    np.testing.assert_allclose(s_across[:, 1:], [[0, 0, np.hypot(0.5, 1.0), 0]] * 2, atol=1e-12)
    np.testing.assert_allclose(s_along[:, 1:], 0, atol=1e-12)


def test_direction_is_the_true_displacement_of_that_step():
    """A bounce: the true motion reverses at step 3, the prediction keeps going. Before the bounce the error is
    0; after it the prediction is AHEAD in its own direction, but along the TRUE motion it is behind."""
    true = np.zeros((1, 5, 8))
    true[0, :, 0] = [10, 11, 12, 11, 10]
    pred = true.copy()
    pred[0, :, 0] = [10, 11, 12, 13, 14]
    along, _ = drift_components(pred, true)["agent"]["total"]
    np.testing.assert_allclose(along[0, 1:], [0, 0, -2, -4])
    s_along, _ = drift_components(pred, true)["agent"]["step"]
    np.testing.assert_allclose(s_along[0, 1:], [0, 0, -2, -2])


def test_missing_objects_and_slow_steps_are_nan():
    true = straight_line(M=1, H=5)
    true[0, 4:, 0:2] = true[0, 3, 0:2]  # agent stops after step 3: steps 4, 5 have no direction
    pred = true.copy()
    pred[0, 2, 4:6] = np.nan  # ball missing at step 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = drift_components(pred, true)
    a_total, _ = out["agent"]["total"]
    assert np.isfinite(a_total[0, 1:4]).all() and np.isnan(a_total[0, 4:]).all()
    b_total, _ = out["ball"]["total"]
    b_step, _ = out["ball"]["step"]
    assert np.isnan(b_total[0, 2]) and np.isfinite(b_total[0, [1, 3, 4, 5]]).all()
    assert np.isnan(b_step[0, 2:4]).all(), "a step needs the prediction at both ends"
    assert np.isfinite(b_step[0, [1, 4, 5]]).all()


def test_velocity_columns_are_not_used():
    true = straight_line()
    pred = true + 0.3
    pred[..., [2, 3, 6, 7]] = np.nan  # token models have no velocities
    out = drift_components(pred, true)
    assert np.isfinite(out["agent"]["total"][0][:, 1:]).all()
