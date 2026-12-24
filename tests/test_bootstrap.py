"""Spec for worldmodel/eval/bootstrap.py. Fails until you implement it."""

import numpy as np
import pytest

from worldmodel.eval.bootstrap import paired_bootstrap


def errors(seed, E=40, W=5):
    return np.random.default_rng(seed).gamma(2.0, 2.0, size=(E, W))


def test_diff_is_the_difference_of_medians_on_the_real_data():
    a = np.array([[1.0], [2.0], [9.0]])
    b = np.array([[5.0], [1.0], [4.0]])
    out = paired_bootstrap(a, b, num_resamples=10)
    assert set(out) == {"diff", "lo", "hi"}
    assert all(type(v) is float for v in out.values())
    assert out["diff"] == pytest.approx(2.0 - 4.0)  # the median of the differences would be +1


def test_both_models_are_scored_on_the_same_draw():
    # A is always exactly 0.5 px worse, so every resample must say 0.5, however lucky the draw.
    b = errors(0)
    out = paired_bootstrap(b + 0.5, b, num_resamples=200)
    assert [out["diff"], out["lo"], out["hi"]] == pytest.approx([0.5, 0.5, 0.5])


def test_whole_episodes_are_resampled_not_windows():
    # 50 identical windows per episode carry no more information than one: same interval.
    a, b = errors(1, E=20, W=1), errors(2, E=20, W=1)
    one = paired_bootstrap(a, b, num_resamples=300)
    many = paired_bootstrap(np.repeat(a, 50, axis=1), np.repeat(b, 50, axis=1), num_resamples=300)
    assert many == pytest.approx(one)
    assert one["lo"] < one["hi"]  # equal ends: drawn without replacement?


def test_interval_width_matches_theory():
    # Standard error of the median of n normal values: sqrt(pi / 2) / sqrt(n). 95% = +-1.96 of those.
    n = 400
    widths = []
    for s in range(8):
        a = np.random.default_rng(100 + s).normal(size=(n, 1))
        out = paired_bootstrap(a, np.zeros((n, 1)), num_resamples=1000)
        widths.append(out["hi"] - out["lo"])
    expected = 2 * 1.96 * np.sqrt(np.pi / 2) / np.sqrt(n)
    assert np.mean(widths) == pytest.approx(expected, rel=0.15)


def test_ci_level_sets_the_width():
    a, b = errors(3), errors(4)
    wide, narrow = (paired_bootstrap(a, b, num_resamples=1000, ci=c) for c in (0.95, 0.5))
    assert wide["lo"] < narrow["lo"] < narrow["hi"] < wide["hi"]


def test_seeded_and_leaves_inputs_and_global_rng_alone():
    a, b = errors(5), errors(6)
    a0, b0 = a.copy(), b.copy()
    np.random.seed(0)
    before = np.random.get_state()[1].copy()
    first = paired_bootstrap(a, b, num_resamples=100, seed=1)
    assert first == paired_bootstrap(a, b, num_resamples=100, seed=1)
    assert first != paired_bootstrap(a, b, num_resamples=100, seed=2)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)
