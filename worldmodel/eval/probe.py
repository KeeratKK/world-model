"""Step 4, check 3: linear probes. Can object positions be read LINEARLY out of a representation?

Recipe: freeze the tokenizer, turn every frame into a feature vector x (N, d), and fit
    y_hat = x @ W + b          y = (agent_x, agent_y, ball_x, ball_y), from the true states
with ridge regression on train. Choose lambda on val, report px error on test (D20: select on val
only). Linear on purpose: a deep probe could compute positions itself, and then we would be
measuring the probe, not the representation (Alain & Bengio 2016, "linear classifier probes").

Feature sets (built in scripts/probe_tokenizer.py):
    onehot   VQ tokens as one-hot per (cell, code) pair: what the transformer sees (step 6).
             A linear map on one-hot is a lookup table, the same as an embedding layer.
    zq       the quantized vectors, flattened 8*8*64 = 4096
    vq_ze    the VQ encoder's output BEFORE quantization: same encoder, so zq vs vq_ze isolates
             what quantization costs
    ae_ze    the plain autoencoder's latent: the reference ceiling
    pixels   raw frames, 12288: the reference floor. Probably strong here: with 3 flat colours
             each object's mask is affine in RGB, and the centroid is linear in the mask while
             the pixel count is constant (it isn't under occlusion, i.e. in contact frames)
    mean     predict the train mean (no fit): what "learned nothing" scores

Ridge regression, closed form. Minimize over W, b:
    || X W + 1 b^T - Y ||^2  +  lam * ||W||^2          (b is NOT penalized)
Center first: mu_x, mu_y are the column means, Xc = X - mu_x, Yc = Y - mu_y. Then
    W = (Xc^T Xc + lam I)^(-1) Xc^T Yc        b = mu_y - mu_x W
The penalty lam*I makes the matrix invertible even when columns are constant or duplicated
(background-only cells, one-hot columns that always co-occur); without it XcT Xc is singular.

Why accumulate sufficient statistics instead of passing X: the train split is 201,000 frames, and
the one-hot features have d = 24,898 used columns (measured), so X itself would be ~20 GB. But
everything the solution needs is in a few sums, which can be built chunk by chunk:
    n, sum_x = sum of rows of X, sum_y, xtx = X^T X, xty = X^T Y
and the centered versions follow from them:
    Xc^T Xc = xtx - n mu_x mu_x^T          Xc^T Yc = xty - n mu_x mu_y^T
A bonus: one set of sums serves every lambda, so the lambda sweep costs one solve per lambda,
not one pass over the data per lambda.

Numerics: products in float64, on the CPU (measured 2026-12-14, see the step 4 log):
- `xtx - n mu mu^T` subtracts two large, nearly equal numbers whenever a feature's mean is big
  next to its spread (z_q: |mean| up to 2, typical std 0.28). This is catastrophic cancellation,
  the reason the "sum of squares minus n mean^2" variance formula is a textbook trap.
- First version: chunk products in float32 on MPS (MPS has no float64), totals in float64. On
  3000 z_q frames the centered X^T X had a smallest eigenvalue of -9.1 (impossible: a sum of
  squares is >= 0) and Cholesky failed. Same sums in float64: -2e-8.
- Second version: subtract a rough mean first ("shifted data" algorithm), still float32. Fixed
  z_q at 3000 frames, but at 20,000 frames Cholesky still failed for every lambda below 1e-3 of
  the feature scale, on all three feature sets: plain float32 matmul noise (each entry sums
  thousands of rounded products) and nothing to do with centering. That is a floor on lambda we
  have no reason to accept; the first smoke run picked the smallest lambda on offer.
- Final: move each chunk to the CPU as float64 BEFORE any product. Every lambda down to 1e-7 of
  the scale then works. Cost on 20,000 frames: 15 s to accumulate one-hot, 6 s pixels, 1 s z_q.
  Order matters: `.cpu().double()`; `.double()` on an MPS tensor fails.
- d ~ 25,000 for one-hot means each d x d float64 matrix is ~5 GB. In `ridge_solve`, make ONE
  working copy and change it in place (Tensor.addr_, .diagonal().add_()); every extra temporary
  is 5 GB more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Columns of the 8-vector state that the probe predicts: agent (x, y), ball (x, y). See D8.
TARGET_COLUMNS = [0, 1, 4, 5]
BODIES = ["agent", "ball"]
THRESHOLDS_PX = (0.5, 1.0, 2.0)


def threshold_key(t: float) -> str:
    """0.5 -> 'under_0.5px', 1.0 -> 'under_1px'."""
    return f"under_{t:g}px"


@dataclass
class RidgeStats:
    """Running sums for ridge regression. All tensors float64 on the CPU.

    n:     number of rows seen so far
    sum_x: (d,)    sum_y: (k,)    xtx: (d, d) X^T X    xty: (d, k) X^T Y
    """

    n: int
    sum_x: torch.Tensor
    sum_y: torch.Tensor
    xtx: torch.Tensor
    xty: torch.Tensor

    @classmethod
    def empty(cls, d: int, k: int) -> "RidgeStats":
        z = dict(dtype=torch.float64, device="cpu")
        
        return cls(0, torch.zeros(d, **z), torch.zeros(k, **z), torch.zeros(d, d, **z), torch.zeros(d, k, **z))

    def update(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        """Add a chunk of rows: X (m, d), Y (m, k), any float dtype, any device (same for both)."""

        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"X and Y have different number of rows, got X with {X.shape[0]} rows and Y with {Y.shape[0]} rows")
        elif X.shape[1] != self.sum_x.shape[0]:
            raise ValueError(f"X has the wrong width; Expected {self.sum_x.shape[0]} but Received {X.shape[1]}")
        elif Y.shape[1] != self.sum_y.shape[0]:
            raise ValueError(f"Y has the wrong width; Expected {self.sum_y.shape[0]} but Received {Y.shape[1]}")     

        X = X.cpu().double()
        Y = Y.cpu().double()

        self.n += X.shape[0]
        self.sum_x += X.sum(dim=0)
        self.sum_y += Y.sum(dim=0)

        self.xtx.addmm_(X.T, X) # equivalent of X.T @ X but without temporary d x d product
        self.xty.addmm_(X.T, Y)

def ridge_solve(stats: RidgeStats, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge with an unpenalized bias, from the running sums.

    returns W (d, k) and b (k,), float64 on the CPU, such that predictions are X @ W + b.
    """

    mu_x = stats.sum_x / stats.n
    mu_y = stats.sum_y / stats.n

    A = stats.xtx.clone()
    A.addr_(mu_x, mu_x, alpha=-stats.n)
    A.diagonal().add_(lam)

    B = stats.xty.clone()
    B.addr_(mu_x, mu_y, alpha=-stats.n)

    # Note for lambda > 0, A is symmetric positive definite
    # So we can use cholesky factorization to solve, which is faster and more stable
    L = torch.linalg.cholesky(A)
    W = torch.cholesky_solve(B, L)

    b = mu_y - mu_x @ W

    return W, b


def ridge_predict(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """X (m, d) any dtype/device -> predictions (m, k), float64 on the CPU."""
    X = X.cpu().double()
    return X @ W + b


def used_columns(indices: torch.Tensor, num_codes: int) -> torch.Tensor:
    """The one-hot columns that occur at least once, as a sorted 1-D long tensor on indices' device.

    indices: (N, H, W) token grids. The column of the token at cell (r, c) holding code k is
        cell * num_codes + k,    where cell = r * W + c   (row-major, like .flatten())
    so there are H * W * num_codes possible columns. Call this on TRAIN tokens only: columns are
    chosen without looking at val/test.
    """

    N, H, W = indices.shape
    indices = indices.reshape(N, H * W)

    cells = torch.arange(H * W, device=indices.device).expand(N, -1)

    columns = cells * num_codes + indices

    used_columns = torch.unique(columns)

    return used_columns


def onehot_features(indices: torch.Tensor, num_codes: int, keep: torch.Tensor) -> torch.Tensor:
    """Token grids -> one-hot features restricted to the columns in `keep`.

    indices: (N, H, W) long. 
    keep: sorted 1-D long tensor of column ids (from `used_columns`).
    returns: (N, len(keep)) float32 on indices' device; entry [i, j] is 1 if frame i contains the
    (cell, code) pair keep[j], else 0. Column j of the output is column keep[j] of the full one-hot.

    A pair that is not in `keep` (never seen in train, but present in a val/test frame) simply
    contributes nothing: its row has fewer than H*W ones. That matches what ridge would do with a
    column that was all zeros in train: its weight would be exactly 0.
    """

    N, H, W = indices.shape

    lookup = torch.full(
        (H * W * num_codes, ),
        -1,
        dtype=torch.long,
        device=indices.device
    )

    lookup[keep] = torch.arange(len(keep), device=indices.device)

    flat = indices.reshape(N, H * W)
    cells = torch.arange(H * W, device=indices.device)
    original_columns = cells[None, :] * num_codes + flat

    # Tells me where each token's one-hot feature should go in reduced feature vector
    positions = lookup[original_columns]
    valid_positions = positions >= 0

    onehot_features = torch.zeros((N, len(keep)), dtype=torch.float32, device=indices.device)

    rows = torch.arange(N, device=indices.device)[:, None].expand_as(positions)

    onehot_features[rows[valid_positions], positions[valid_positions]] = 1.0

    return onehot_features


def position_errors(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """pred, true (N, 4) as (agent_x, agent_y, ball_x, ball_y) -> (N, 2) Euclidean error in px,
    column 0 the agent, column 1 the ball."""

    diff = true - pred

    return np.stack([
        np.linalg.norm(diff[:, :2], axis=1),
        np.linalg.norm(diff[:, 2:], axis=1)
    ], axis=1)


def summarize_errors(err: np.ndarray, contact: np.ndarray) -> dict:
    """Distribution of one body's per-frame errors, overall and split by agent-ball contact.

    err: (N,) px. contact: (N,) bool, True on frames where the agent and ball touch.
    returns {"all": s, "contact": s, "no_contact": s} where s is None for an empty subset, else
        {"n": int, "mean": float, "median": float, "p95": float, "max": float,
         threshold_key(t): float for t in THRESHOLDS_PX}    (share of frames with err < t)
    Median and p95 as NumPy computes them (np.median, np.percentile with its default linear
    interpolation). Plain Python numbers, so the dict can go straight into json.dump.

    Why not just the mean (D20): one bad frame can hide in a mean. The thresholds say how many
    frames are good enough for step 8, where this probe reads positions out of imagined frames;
    its own error is the measurement noise of that metric.
    """

    def summarize_subset(errors: np.ndarray) -> dict | None:

        if len(errors) == 0:
            return None

        metrics = {
            "n": len(errors),
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "p95": float(np.percentile(errors, 95)),
            "max": float(np.max(errors)),
        }

        for t in THRESHOLDS_PX:
            metrics[threshold_key(t)] = float(np.mean(errors < t))

        return metrics

    return {
        "all": summarize_subset(err),
        "contact": summarize_subset(err[contact]),
        "no_contact": summarize_subset(err[~contact])
    }
