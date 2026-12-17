"""Spec for `horizon_summary` in worldmodel/eval/horizon.py. Fails until you implement it.

Hand-built windows: the true agent sits at (20, 20) and the ball at (50, 50) (no contact), and the
predicted agent is offset by hand-picked amounts, so every expected number is worked out by hand.
"""

import math

import numpy as np
import pytest

from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.horizon import MAX_ERR_PX, horizon_summary

CFG = PhysicsConfig()
THR = {"agent": 10.0, "ball": 8.0}
STATS = {"mean", "median", "missing", "diverged"}


def windows(M, H, contact=()):
    """True states (M, H+1, 8); windows listed in `contact` have the ball touching the agent."""
    true = np.zeros((M, H + 1, 8))
    true[:, :, 0:2] = 20.0
    true[:, :, 4:6] = 50.0
    for m in contact:
        true[m, :, 4:6] = [26.0, 20.0]  # 6 px apart < 5 + 4
    return true, true.copy()


def summary(pred, true, **kw):
    kw.setdefault("threshold", THR)
    return horizon_summary(pred, true, CFG, **kw)


def test_structure_and_plain_floats():
    true, pred = windows(4, 5, contact=[1])
    out = summary(pred, true)
    assert out["n_windows"] == 4 and out["n_contact"] == 1
    for body in ["agent", "ball"]:
        for subset in ["all", "contact", "no_contact"]:
            s = out[body][subset]
            assert set(s) == STATS
            for curve in s.values():
                assert isinstance(curve, list) and len(curve) == 6
                assert all(type(v) is float for v in curve)
    assert out["agent"]["all"]["mean"] == [0.0] * 6  # a perfect prediction


def test_mean_and_median_are_euclidean():
    true, pred = windows(3, 2)
    pred[0, 1, 0] += 0.0
    pred[1, 1, 0:2] += [3.0, 4.0]  # 5 px (L1 would say 7)
    pred[2, 1, 0] += 1.0
    s = summary(pred, true)["agent"]["all"]
    assert s["mean"][1] == pytest.approx(2.0)  # (0 + 5 + 1) / 3
    assert s["median"][1] == pytest.approx(1.0)


def test_missing_counts_as_max_error():
    true, pred = windows(4, 2)
    pred[0, 1, 0:2] = np.nan
    pred[1, 1, 1] = np.nan  # ONE NaN coordinate is enough
    s = summary(pred, true)["agent"]["all"]
    assert s["missing"][1] == pytest.approx(0.5)
    assert s["mean"][1] == pytest.approx(MAX_ERR_PX / 2)  # (D + D + 0 + 0) / 4: not dropped
    assert s["missing"][0] == 0.0 and s["missing"][2] == 0.0


def test_absurd_and_infinite_errors_are_capped():
    true, pred = windows(2, 1)
    pred[0, 1, 0] = 1e9
    pred[1, 1, 1] = np.inf
    s = summary(pred, true)["agent"]["all"]
    assert s["mean"][1] == pytest.approx(MAX_ERR_PX)
    assert s["missing"][1] == 0.0, "off-screen is wrong, not missing"


def test_velocity_columns_are_ignored():
    # Token models have no velocities: NaN there must not count as missing.
    true, pred = windows(2, 3)
    pred[:, :, 2:4] = np.nan
    pred[:, :, 6:8] = np.nan
    s = summary(pred, true)
    assert s["agent"]["all"]["missing"] == [0.0] * 4 and s["ball"]["all"]["mean"] == [0.0] * 4


def test_max_err_parameter():
    true, pred = windows(1, 1)
    pred[0, 1, 0] = np.nan
    assert summary(pred, true, max_err=7.0)["agent"]["all"]["mean"][1] == pytest.approx(7.0)


# ---- divergence -----------------------------------------------------------------------------------


def agent_errors(errs):
    """One window whose agent error at step k is errs[k]."""
    true, pred = windows(1, len(errs) - 1)
    pred[0, :, 0] += np.asarray(errs, dtype=float)
    return pred, true


def test_divergence_needs_persist_consecutive_steps_and_is_causal():
    #        k:  0   1   2  3   4   5   6  7  8
    errs = [0, 11, 11, 0, 11, 11, 11, 0, 0]
    d = summary(*agent_errors(errs), persist=3)["agent"]["all"]["diverged"]
    # The first run (k=1..2) is too short; the second completes at k=6 and is never undone.
    assert d == [0.0] * 6 + [1.0] * 3


def test_persist_parameter():
    d = summary(*agent_errors([0, 11, 11, 0, 0]), persist=2)["agent"]["all"]["diverged"]
    assert d == [0.0, 0.0, 1.0, 1.0, 1.0]
    d = summary(*agent_errors([0, 11, 0, 0, 0]), persist=1)["agent"]["all"]["diverged"]
    assert d == [0.0, 1.0, 1.0, 1.0, 1.0]


def test_threshold_is_strict_and_per_body():
    # Exactly at the threshold is not above it.
    d = summary(*agent_errors([10, 10, 10, 10]), persist=1)["agent"]["all"]["diverged"]
    assert d == [0.0] * 4
    # 9 px on both bodies: above the ball's 8, below the agent's 10.
    true, pred = windows(1, 2)
    pred[0, :, 0] += 9.0
    pred[0, :, 4] += 9.0
    out = summary(pred, true, persist=1)
    assert out["agent"]["all"]["diverged"] == [0.0] * 3 and out["ball"]["all"]["diverged"] == [1.0] * 3


def test_missing_steps_count_towards_divergence():
    pred, true = agent_errors([0, 0, 0, 0])
    pred[0, 1:, 0] = np.nan
    assert summary(pred, true, persist=3)["agent"]["all"]["diverged"] == [0.0, 0.0, 0.0, 1.0]


def test_divergence_is_a_fraction_of_windows():
    true, pred = windows(4, 3)
    pred[0, 1:, 0] += 20.0  # diverges at k=3 with persist 3
    pred[1, 2:, 0] += 20.0  # only 2 steps above: not yet
    d = summary(pred, true, persist=3)["agent"]["all"]["diverged"]
    assert d == [0.0, 0.0, 0.0, 0.25]


# ---- subsets ----------------------------------------------------------------------------------------


def test_contact_subsets():
    true, pred = windows(3, 1, contact=[2])
    pred[2, 1, 0] += 6.0  # only the contact window is wrong
    s = summary(pred, true)["agent"]
    assert s["contact"]["mean"][1] == pytest.approx(6.0)
    assert s["no_contact"]["mean"][1] == 0.0
    assert s["all"]["mean"][1] == pytest.approx(2.0)


def test_empty_subset_is_none():
    true, pred = windows(2, 1)
    out = summary(pred, true)
    assert out["n_contact"] == 0
    assert out["agent"]["contact"] is None and out["ball"]["contact"] is None
    assert out["agent"]["no_contact"] is not None


def test_inputs_untouched():
    true, pred = windows(2, 3)
    pred[0, 1, 0] = np.nan
    p0, t0 = pred.copy(), true.copy()
    summary(pred, true)
    np.testing.assert_array_equal(pred, p0)
    np.testing.assert_array_equal(true, t0)
    assert math.isnan(pred[0, 1, 0])
