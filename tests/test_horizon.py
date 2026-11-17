"""Spec for worldmodel/eval/horizon.py. Fails until you implement it."""

import json

import numpy as np
import pytest

from worldmodel.data import collect_episode
from worldmodel.env import PhysicsConfig
from worldmodel.eval.horizon import (
    constant_velocity,
    horizon_curves,
    make_eval_windows,
    position_errors,
    zero_motion,
)

CFG = PhysicsConfig()


def encoded(n=2, t=20):
    """state[e, t] = 1000*e + t in every column, action[e, t] = 1000*e + t."""
    code = 1000 * np.arange(n)[:, None] + np.arange(t + 1)[None, :]
    return np.repeat(code[..., None], 8, axis=-1).astype(np.float32), code[:, :t].astype(np.int64)


# ---- windows ------------------------------------------------------------------------------------


def test_window_shapes_and_count():
    states, actions = encoded(n=2, t=20)
    s0, acts, true = make_eval_windows(states, actions, horizon=5, stride=5)
    # starts 0, 5, 10, 15 (15 + 5 = 20 is the last state index) -> 4 per episode
    assert s0.shape == (8, 8) and acts.shape == (8, 5) and true.shape == (8, 6, 8)


def test_windows_cover_the_expected_starts_and_are_aligned():
    states, actions = encoded(n=2, t=20)
    s0, acts, true = make_eval_windows(states, actions, horizon=5, stride=5)
    code = true[..., 0].astype(int)
    starts = {(c // 1000, c % 1000) for c in code[:, 0]}
    assert starts == {(e, t) for e in (0, 1) for t in (0, 5, 10, 15)}
    np.testing.assert_array_equal(s0, true[:, 0])
    assert (np.diff(code, axis=1) == 1).all(), "window states are not consecutive"
    np.testing.assert_array_equal(acts, code[:, :-1], err_msg="actions not aligned with states[:, :-1]")


def test_last_window_ends_exactly_at_the_episode_end():
    states, actions = encoded(n=1, t=20)
    _, _, true = make_eval_windows(states, actions, horizon=7, stride=1)
    assert len(true) == 20 - 7 + 1
    assert true[..., 0].max() == 20


# ---- baselines ----------------------------------------------------------------------------------


def free_flight(m=3, h=6, seed=0):
    rng = np.random.default_rng(seed)
    s0 = rng.normal(size=(m, 8)).astype(np.float32)
    return s0, np.zeros((m, h), dtype=np.int64)


def test_zero_motion():
    s0, acts = free_flight()
    pred = zero_motion(s0, acts)
    assert pred.shape == (3, 7, 8)
    np.testing.assert_array_equal(pred, np.broadcast_to(s0[:, None], pred.shape))
    pred[0, 1, 0] = 99.0  # must be a real, writable array
    assert s0[0, 0] != 99.0, "zero_motion returned a view that aliases s0"


def test_constant_velocity_straight_lines():
    s0, acts = free_flight()
    pred = constant_velocity(s0, acts)
    assert pred.shape == (3, 7, 8)
    np.testing.assert_array_equal(pred[:, 0], s0)
    for k in range(7):
        np.testing.assert_allclose(pred[:, k, 0:2], s0[:, 0:2] + k * s0[:, 2:4], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(pred[:, k, 4:6], s0[:, 4:6] + k * s0[:, 6:8], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(pred[..., [2, 3, 6, 7]], np.broadcast_to(s0[:, None, [2, 3, 6, 7]], (3, 7, 4)))


def test_constant_velocity_does_not_modify_its_input():
    s0, acts = free_flight()
    before = s0.copy()
    constant_velocity(s0, acts)
    np.testing.assert_array_equal(s0, before)


# ---- scoring ------------------------------------------------------------------------------------


def test_position_errors_are_euclidean_per_body():
    true = np.zeros((2, 3, 8), dtype=np.float32)
    pred = true.copy()
    pred[:, :, 0:2] = [3.0, 4.0]  # agent off by (3, 4) -> 5 px
    pred[:, :, 2:4] = 100.0  # velocity errors must not count
    pred[1, 2, 4:6] = [6.0, 8.0]  # ball off by 10 px in one place
    err = position_errors(pred, true)
    assert set(err) == {"agent", "ball"}
    np.testing.assert_allclose(err["agent"], 5.0)
    assert err["ball"].shape == (2, 3) and err["ball"][1, 2] == pytest.approx(10.0) and err["ball"].sum() == pytest.approx(10.0)


def far_apart(m, h):
    """True states with the agent and ball well separated (no contact)."""
    s = np.zeros((m, h + 1, 8), dtype=np.float32)
    s[..., 0:2], s[..., 4:6] = 10.0, 50.0
    return s


def test_horizon_curves_structure_and_contact_split():
    true = far_apart(3, 4)
    true[1, 2, 4:6] = true[1, 2, 0:2]  # window 1 has the bodies overlapping at one step
    pred = true.copy()
    pred[..., 4] += np.arange(3)[:, None]  # ball x error: 0, 1, 2 px for windows 0, 1, 2
    c = horizon_curves(pred, true, CFG)
    assert c["n_windows"] == 3 and c["n_contact"] == 1
    for body in ["agent", "ball"]:
        assert set(c[body]) == {"all", "contact", "no_contact"}
        assert len(c[body]["all"]) == 5
    assert c["ball"]["all"][1] == pytest.approx(1.0)  # mean of 0, 1, 2
    assert c["ball"]["contact"][1] == pytest.approx(1.0)  # window 1 only
    assert c["ball"]["no_contact"][1] == pytest.approx(1.0)  # mean of windows 0 and 2
    assert c["agent"]["all"] == [0.0] * 5
    json.dumps(c)  # must be plain Python types


def test_horizon_curves_empty_subset_is_none():
    true = far_apart(2, 3)
    c = horizon_curves(true.copy(), true, CFG)
    assert c["n_contact"] == 0 and c["ball"]["contact"] is None and c["ball"]["no_contact"] is not None


def test_constant_velocity_beats_zero_motion_on_real_data():
    """Physics sanity check: one step ahead, 'keep moving' must beat 'stand still' for both bodies."""
    ep = collect_episode(seed=0, num_steps=200)
    s0, acts, true = make_eval_windows(ep.states[None], ep.actions[None].astype(np.int64), 10, 5)
    cz = horizon_curves(zero_motion(s0, acts), true, CFG)
    cv = horizon_curves(constant_velocity(s0, acts), true, CFG)
    for body in ["agent", "ball"]:
        assert cz[body]["all"][0] == 0.0 and cv[body]["all"][0] == 0.0
        assert cv[body]["all"][1] < cz[body]["all"][1]
