"""Spec for worldmodel/eval/probe.py. Fails until you implement it.

Ridge results are checked against a different route to the same answer: least squares on an
augmented system (append sqrt(lam) * I below the centered X, zeros below the centered Y), which
minimizes the same objective without ever forming X^T X.
"""

import math

import numpy as np
import pytest
import torch

from worldmodel.eval.probe import (
    THRESHOLDS_PX,
    RidgeStats,
    onehot_features,
    position_errors,
    ridge_predict,
    ridge_solve,
    summarize_errors,
    threshold_key,
    used_columns,
)


def make_data(n=200, d=6, k=3, noise=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64) * 3 + 2
    W = torch.randn(d, k, generator=g, dtype=torch.float64)
    b = torch.randn(k, generator=g, dtype=torch.float64) * 10
    Y = X @ W + b + noise * torch.randn(n, k, generator=g, dtype=torch.float64)
    return X, Y, W, b


def stats_of(X, Y, chunk=None):
    s = RidgeStats.empty(X.shape[1], Y.shape[1])
    chunk = chunk or len(X)
    for i in range(0, len(X), chunk):
        s.update(X[i : i + chunk], Y[i : i + chunk])
    return s


def reference_ridge(X, Y, lam):
    """Augmented least squares on centered data: same objective, different algorithm."""
    X, Y = X.double().numpy(), Y.double().numpy()
    mx, my = X.mean(0), Y.mean(0)
    d = X.shape[1]
    A = np.vstack([X - mx, math.sqrt(lam) * np.eye(d)])
    B = np.vstack([Y - my, np.zeros((d, Y.shape[1]))])
    W = np.linalg.lstsq(A, B, rcond=None)[0]
    return W, my - mx @ W


# --- RidgeStats.update ---


def test_update_matches_direct_sums_and_is_float64_on_cpu():
    X, Y, _, _ = make_data()
    s = stats_of(X.float(), Y.float(), chunk=50)  # float32 in, float64 out
    for t in [s.sum_x, s.sum_y, s.xtx, s.xty]:
        assert t.dtype == torch.float64 and t.device.type == "cpu"
    assert s.n == len(X)
    Xf, Yf = X.float().double(), Y.float().double()
    torch.testing.assert_close(s.sum_x, Xf.sum(0))
    torch.testing.assert_close(s.sum_y, Yf.sum(0))
    torch.testing.assert_close(s.xtx, Xf.T @ Xf)
    torch.testing.assert_close(s.xty, Xf.T @ Yf)


def test_float32_chunks_survive_large_feature_means():
    """Catastrophic cancellation: float32 features with mean 1000 and std 1.

    X^T X entries are ~2e9 while the centered ones are ~2e3. Float32 products keep ~7 digits, so
    the centered matrix would be mostly rounding error (garbage fit, or Cholesky fails). Products
    in float64 keep ~16 digits, and the fit matches the reference.
    """
    X, Y, _, _ = make_data(n=2000, d=20, noise=1.0, seed=2)
    X = (X - X.mean(0)) / X.std(0) + 1000.0
    lam = 1.0
    W32, b32 = ridge_solve(stats_of(X.float(), Y.float(), chunk=500), lam)
    W_ref, b_ref = reference_ridge(X.float(), Y.float(), lam)
    np.testing.assert_allclose(W32.numpy(), W_ref, atol=1e-3)
    pred = ridge_predict(X.float(), W32, b32).numpy()
    pred_ref = X.float().double().numpy() @ W_ref + b_ref
    np.testing.assert_allclose(pred, pred_ref, atol=1e-2)


def test_chunked_updates_equal_one_update():
    X, Y, _, _ = make_data(n=203)
    a, b = stats_of(X, Y), stats_of(X, Y, chunk=17)  # 17 does not divide 203: a short last chunk
    assert a.n == b.n == 203
    for name in ["sum_x", "sum_y", "xtx", "xty"]:
        torch.testing.assert_close(getattr(a, name), getattr(b, name))


def test_update_rejects_mismatched_shapes():
    s = RidgeStats.empty(4, 2)
    with pytest.raises(ValueError):
        s.update(torch.zeros(10, 4), torch.zeros(9, 2))  # rows differ
    with pytest.raises(ValueError):
        s.update(torch.zeros(10, 5), torch.zeros(10, 2))  # wrong d
    with pytest.raises(ValueError):
        s.update(torch.zeros(10, 4), torch.zeros(10, 3))  # wrong k


# --- ridge_solve / ridge_predict ---


def test_recovers_an_exact_linear_map():
    X, Y, W, b = make_data(noise=0.0)
    W_hat, b_hat = ridge_solve(stats_of(X, Y), lam=1e-9)
    assert W_hat.dtype == b_hat.dtype == torch.float64
    assert W_hat.shape == W.shape and b_hat.shape == b.shape
    torch.testing.assert_close(W_hat, W, atol=1e-6, rtol=0)
    torch.testing.assert_close(b_hat, b, atol=1e-5, rtol=0)


@pytest.mark.parametrize("lam", [0.1, 10.0, 1000.0])
def test_matches_augmented_least_squares(lam):
    X, Y, _, _ = make_data(noise=1.0, seed=1)
    W_hat, b_hat = ridge_solve(stats_of(X, Y, chunk=50), lam)
    W_ref, b_ref = reference_ridge(X, Y, lam)
    np.testing.assert_allclose(W_hat.numpy(), W_ref, atol=1e-8)
    np.testing.assert_allclose(b_hat.numpy(), b_ref, atol=1e-8)


def test_bias_is_not_penalized():
    """Huge lambda shrinks W to ~0, so every prediction becomes the mean of Y (not 0)."""
    X, Y, _, _ = make_data()
    W, b = ridge_solve(stats_of(X, Y), lam=1e12)
    assert W.abs().max() < 1e-6
    torch.testing.assert_close(b, Y.mean(0), atol=1e-4, rtol=0)


def test_shifting_a_feature_changes_only_the_bias():
    """Centering makes the fit blind to constant offsets: predictions stay identical."""
    X, Y, _, _ = make_data(noise=1.0)
    shifted = X.clone()
    shifted[:, 2] += 1e4
    W1, b1 = ridge_solve(stats_of(X, Y), lam=1.0)
    W2, b2 = ridge_solve(stats_of(shifted, Y), lam=1.0)
    torch.testing.assert_close(W1, W2, atol=1e-6, rtol=0)
    torch.testing.assert_close(ridge_predict(X, W1, b1), ridge_predict(shifted, W2, b2), atol=1e-6, rtol=0)


def test_constant_and_duplicate_columns_are_fine_with_lam():
    """Singular X^T X (like background-only cells): lam makes it solvable; a constant gets weight 0."""
    X, Y, _, _ = make_data(noise=1.0)
    X = torch.cat([X, torch.full((len(X), 1), 7.0, dtype=torch.float64), X[:, :1]], dim=1)
    W, b = ridge_solve(stats_of(X, Y), lam=1.0)
    assert torch.isfinite(W).all() and torch.isfinite(b).all()
    assert W[-2].abs().max() < 1e-9  # the constant column
    torch.testing.assert_close(W[0], W[-1])  # duplicates share the weight equally
    W_ref, b_ref = reference_ridge(X, Y, 1.0)
    np.testing.assert_allclose(W.numpy(), W_ref, atol=1e-8)


def test_solve_does_not_modify_the_stats():
    X, Y, _, _ = make_data()
    s = stats_of(X, Y)
    before = s.xtx.clone(), s.xty.clone(), s.sum_x.clone()
    ridge_solve(s, lam=5.0)
    for a, b in zip(before, (s.xtx, s.xty, s.sum_x)):
        assert torch.equal(a, b)


def test_predict_returns_float64_cpu():
    X, Y, _, _ = make_data()
    W, b = ridge_solve(stats_of(X, Y), lam=1.0)
    P = ridge_predict(X.float(), W, b)
    assert P.dtype == torch.float64 and P.device.type == "cpu" and P.shape == Y.shape
    torch.testing.assert_close(P, X.float().double() @ W + b)


# --- used_columns / onehot_features ---


def grids():
    """Two 2x2 token grids with 3 codes: columns = cell * 3 + code."""
    return torch.tensor([[[0, 2], [1, 1]],
                         [[0, 1], [1, 2]]])  # fmt: skip


def test_used_columns_are_sorted_unique_cell_code_pairs():
    # frame 0: cells 0..3 hold codes 0,2,1,1 -> columns 0, 5, 7, 10
    # frame 1: codes 0,1,1,2                 -> columns 0, 4, 7, 11
    cols = used_columns(grids(), num_codes=3)
    assert cols.dtype == torch.long
    assert cols.tolist() == [0, 4, 5, 7, 10, 11]


def test_onehot_features_marks_the_right_columns():
    keep = used_columns(grids(), num_codes=3)
    F = onehot_features(grids(), 3, keep)
    assert F.shape == (2, 6) and F.dtype == torch.float32
    assert F.tolist() == [[1, 0, 1, 1, 1, 0],
                          [1, 1, 0, 1, 0, 1]]  # fmt: skip


def test_pairs_outside_keep_contribute_nothing():
    keep = used_columns(grids()[:1], num_codes=3)  # "train" = frame 0 only: [0, 5, 7, 10]
    F = onehot_features(grids(), 3, keep)
    assert F.shape == (2, 4)
    assert F.tolist() == [[1, 1, 1, 1],
                          [1, 0, 1, 0]]  # frame 1's columns 4 and 11 were never seen  # fmt: skip
    # none of frame 1's pairs (columns 0, 4, 7, 11) are kept: an all-zero row
    assert onehot_features(grids()[1:], 3, torch.tensor([5, 10])).tolist() == [[0, 0]]


def test_onehot_on_real_shapes_has_one_one_per_cell():
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 512, (50, 8, 8), generator=g)
    keep = used_columns(idx, 512)
    F = onehot_features(idx, 512, keep)
    assert F.shape == (50, len(keep))
    assert (F.sum(1) == 64).all()
    # A linear map on one-hot is a lookup table: weights = column ids recover the sum of column ids.
    full_cols = (torch.arange(64).view(1, 8, 8) * 512 + idx).flatten(1)
    torch.testing.assert_close(F @ keep.float(), full_cols.sum(1).float())


# --- position_errors / summarize_errors ---


def test_position_errors_are_euclidean_per_body():
    true = np.array([[10.0, 10, 30, 30], [0, 0, 0, 0]])
    pred = np.array([[13.0, 14, 30, 31], [0, 0, 6, 8]])
    err = position_errors(pred, true)
    assert err.shape == (2, 2)
    np.testing.assert_allclose(err, [[5.0, 1.0], [0.0, 10.0]])


def test_summary_numbers_by_hand():
    err = np.array([0.1, 0.4, 0.6, 1.5, 3.0])
    contact = np.array([False, False, False, True, True])
    s = summarize_errors(err, contact)
    assert set(s) == {"all", "contact", "no_contact"}
    a = s["all"]
    assert set(a) == {"n", "mean", "median", "p95", "max"} | {threshold_key(t) for t in THRESHOLDS_PX}
    assert a["n"] == 5 and isinstance(a["n"], int)
    assert a["mean"] == pytest.approx(1.12)
    assert a["median"] == pytest.approx(0.6)
    assert a["p95"] == pytest.approx(np.percentile(err, 95))
    assert a["max"] == pytest.approx(3.0)
    assert a["under_0.5px"] == pytest.approx(0.4)
    assert a["under_1px"] == pytest.approx(0.6)
    assert a["under_2px"] == pytest.approx(0.8)
    assert s["contact"]["n"] == 2 and s["contact"]["mean"] == pytest.approx(2.25)
    assert s["contact"]["median"] == pytest.approx(2.25)  # even count: average of the middle two
    assert s["no_contact"]["under_0.5px"] == pytest.approx(2 / 3)
    assert all(isinstance(v, (int, float)) and not isinstance(v, np.generic) for v in a.values())


def test_thresholds_are_strict():
    s = summarize_errors(np.array([0.5, 1.0, 2.0]), np.zeros(3, dtype=bool))
    assert s["all"]["under_0.5px"] == 0.0 and s["all"]["under_1px"] == pytest.approx(1 / 3)


def test_empty_subset_is_none():
    s = summarize_errors(np.array([1.0, 2.0]), np.zeros(2, dtype=bool))
    assert s["contact"] is None and s["no_contact"]["n"] == 2
