"""Step 6 diagnosis: what kind of error builds up in a rollout, bias or scatter (agreed 2026-12-21).

The transformer and the GRU are nearly level at k=1, but by k=25 the transformer is ~1.5x worse, mostly on
the agent and also without collisions. D46 measured a one-step bias (the agent ~0.06 px/step too far along
its velocity). If such a bias adds up, the error is mostly ALONG the direction of motion with a consistent
sign. If the error is random noise that compounds, it is spread in both directions with no consistent sign.

Each error vector is split relative to a direction d (the TRUE motion):

    along  = e . d/|d|        signed: > 0 means ahead of the truth (overshoot), < 0 behind (lag)
    across = |e x d/|d||      unsigned: sideways error (its sign would only say left/right of the
                              motion, which means nothing on average)

so along^2 + across^2 = |e|^2. Where |d| is below min_norm the direction is meaningless (an object at
rest, or one sitting on the floor), and both are NaN; averages then skip it.

Two decompositions per body (drift_components), both indexed by k like the horizon curves (column 0 is
k = 0, the last context frame, and is always NaN here):

    "total": e = p_pred[k] - p_true[k],                          d = p_true[k] - p_true[k-1]
             the error built up so far, split along the CURRENT true motion
    "step":  e = (p_pred[k] - p_pred[k-1]) - (p_true[k] - p_true[k-1]),  same d
             only what step k itself added: a per-step bias shows up here directly, without the
             history that "total" carries (after a bounce, an old overshoot can point any way)

Positions come from decoded frames, so they have ~0.12 px of noise; a per-step difference has ~0.17. Means
over 1500 windows make that small next to a 0.06 px bias.
"""

from __future__ import annotations

import numpy as np

BODY_POS = {"agent": slice(0, 2), "ball": slice(4, 6)}  # position columns of an (..., 8) state


def project_error(err: np.ndarray, direction: np.ndarray, min_norm: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Split error vectors along / across directions.

    err, direction: (..., 2) arrays of the same shape (x, y in px)
    min_norm:       directions shorter than this give NaN (px; 0.25 px/step = slow)
    returns:        (along, across), each of shape (...): along signed, across >= 0. NaN where the
                    direction is too short, or where err or direction contains a NaN.
    """

    norm = np.linalg.norm(direction, axis=-1)
    valid_dirs = (norm >= min_norm) & np.isfinite(norm)

    unit_dir = np.zeros_like(direction, dtype=float)
    np.divide(direction, norm[..., None], out=unit_dir, where=valid_dirs[..., None])

    along = np.sum(err * unit_dir, axis=-1)

    # Instead of cross product, we can rotate first and then just dot
    across = np.abs( np.sum(err * np.stack([-unit_dir[..., 1], unit_dir[..., 0]], axis=-1), axis=-1) )

    valid_dirs &= np.all(np.isfinite(err), axis=-1)

    along = np.where(valid_dirs, along, np.nan)
    across = np.where(valid_dirs, across, np.nan)

    return along, across


def drift_components(pred: np.ndarray, true: np.ndarray, min_norm: float = 0.25) -> dict:
    """The "total" and "step" decompositions above, for both bodies.

    pred, true: (M, H+1, 8) states, as horizon_summary takes them (only position columns are read; a
                NaN predicted position means the object is missing)
    returns:    {"agent": {"total": (along, across), "step": (along, across)}, "ball": {...}}, each
                array (M, H+1), column 0 all NaN (k = 0 has no previous step)
    """

    result = {}
    M, _, _ = pred.shape

    col_zero = np.full((M, 1), np.nan)

    for body, pos_slice in BODY_POS.items():
        pos_pred = pred[:, :, pos_slice]
        pos_true = true[:, :, pos_slice]

        dir = pos_true[:, 1:] - pos_true[:, :-1]

        total_err = pos_pred[:, 1:] - pos_true[:, 1:]

        total_along, total_across = project_error(total_err, dir, min_norm)

        step_err = pos_pred[:, 1:] - pos_pred[:, :-1] - dir

        step_along, step_across = project_error(step_err, dir, min_norm)

        result[body] = {
            "total": (
                np.concatenate([col_zero, total_along], axis=1),
                np.concatenate([col_zero, total_across], axis=1),
            ),
            "step": (
                np.concatenate([col_zero, step_along], axis=1),
                np.concatenate([col_zero, step_across], axis=1)
            )
        }


    return result
