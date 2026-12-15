"""Step 4, check 3: linear probes for object positions on frozen tokenizer features.

Usage:
    python scripts/probe_tokenizer.py
    python scripts/probe_tokenizer.py --features zq,pixels --max-train-frames 20000   # quick

For each feature set (see worldmodel/eval/probe.py): accumulate ridge statistics on train, solve
for every lambda in the grid, pick the lambda with the lowest mean val error (both bodies), then
score test with it. Never selects on test (D20).

Writes to <out>/ (default runs/probe/):
    results.json   per feature set: chosen lambda, val + test error summaries per body, split by
                   contact; plus the predict-the-mean baseline
    lambda.csv     mean val error for every (feature set, lambda): check the chosen one is not at
                   the edge of the grid
    summary.md     one table, test split: mean / median / p95 / max / share under 1 px

Lambda grid: relative to the scale of the features, lam = r * trace(Xc^T Xc) / d for r in
--lam-ratios, so the same grid makes sense for one-hot counts and for pixel values.

Memory: one-hot has ~25k columns, so its X^T X is ~5 GB in float64 and each solve needs two more
matrices that size. Pixels: 12288 columns, ~1.2 GB. The others are small.
"""

import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.frames import frames_to_float, load_split_frames
from worldmodel.data.stats import contact_mask_from_states
from worldmodel.data.transitions import load_split_states
from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.probe import (
    BODIES,
    TARGET_COLUMNS,
    RidgeStats,
    onehot_features,
    position_errors,
    ridge_predict,
    ridge_solve,
    summarize_errors,
    used_columns,
)
from worldmodel.training.device import pick_device

ALL_FEATURES = ["onehot", "zq", "vq_ze", "ae_ze", "pixels"]

_spec = importlib.util.spec_from_file_location("inspect_recon", Path(__file__).parent / "inspect_recon.py")
_inspect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inspect)
load_model = _inspect.load_model  # same checkpoint loader as inspect_recon.py


def load_split(data: str, split: str, device, max_frames: int | None, seed: int):
    """uint8 frames on the device, targets (N, 4) and per-frame contact flags, row-aligned.

    With max_frames, a random subset of frames (seeded, sorted) instead of the whole split.
    """
    frames = load_split_frames(data, split)
    states, _ = load_split_states(data, split)
    states = states.reshape(-1, 8)
    assert len(frames) == len(states), "frames and states are not aligned"
    if max_frames is not None and max_frames < len(frames):
        idx = np.sort(np.random.default_rng(seed).choice(len(frames), max_frames, replace=False))
        frames, states = frames[idx], states[idx]
    contact = contact_mask_from_states(states, PhysicsConfig())
    return torch.from_numpy(frames).to(device), states[:, TARGET_COLUMNS].astype(np.float64), contact


class Featurizer:
    """Turns a chunk of uint8 frames into one feature set's (m, d) matrix, on the device."""

    def __init__(self, kind: str, vq, ae, keep: torch.Tensor | None = None):
        self.kind, self.vq, self.ae, self.keep = kind, vq, ae, keep

    @torch.no_grad()
    def __call__(self, frames_u8: torch.Tensor) -> torch.Tensor:
        x = frames_to_float(frames_u8)
        if self.kind == "pixels":
            return x.flatten(1)
        if self.kind == "ae_ze":
            return self.ae.encode(x).flatten(1)
        z_e = self.vq.autoencoder.encode(x)
        if self.kind == "vq_ze":
            return z_e.flatten(1)
        _, idx, _ = self.vq.quantizer(z_e)
        if self.kind == "zq":
            return self.vq.quantizer.embed(idx).flatten(1)
        if self.kind == "onehot":
            return onehot_features(idx, self.vq.num_codes, self.keep)
        raise ValueError(f"unknown feature set {self.kind!r}")


@torch.no_grad()
def train_tokens(vq, frames: torch.Tensor, chunk: int) -> torch.Tensor:
    return torch.cat([vq.encode_indices(frames_to_float(frames[i : i + chunk])) for i in range(0, len(frames), chunk)])


def accumulate(feat: Featurizer, frames, targets: np.ndarray, chunk: int) -> RidgeStats:
    stats = None
    for i in range(0, len(frames), chunk):
        X = feat(frames[i : i + chunk])
        Y = torch.from_numpy(targets[i : i + chunk]).to(X.device, X.dtype)
        if stats is None:
            stats = RidgeStats.empty(X.shape[1], Y.shape[1])
        stats.update(X, Y)
    return stats


def feature_scale(stats: RidgeStats) -> float:
    """trace(Xc^T Xc) / d: the average centered sum of squares per feature."""
    centered_diag = stats.xtx.diagonal() - stats.sum_x**2 / stats.n
    return float(centered_diag.mean())


def predict_all(feat: Featurizer, frames, Ws: list, bs: list, chunk: int) -> list[np.ndarray]:
    """Predictions of several solutions in ONE pass over the frames (features computed once)."""
    W = torch.cat(Ws, dim=1)
    b = torch.cat(bs)
    out = torch.cat([ridge_predict(feat(frames[i : i + chunk]), W, b) for i in range(0, len(frames), chunk)])
    k = Ws[0].shape[1]
    return [out[:, j * k : (j + 1) * k].numpy() for j in range(len(Ws))]


def summarize(pred: np.ndarray, targets: np.ndarray, contact: np.ndarray) -> dict:
    err = position_errors(pred, targets)
    return {body: summarize_errors(err[:, j], contact) for j, body in enumerate(BODIES)}


def mean_err(pred: np.ndarray, targets: np.ndarray) -> float:
    return float(position_errors(pred, targets).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vqvae", type=Path, default=Path("runs/vqvae_restart"))
    p.add_argument("--ae", type=Path, default=Path("runs/autoencoder"))
    p.add_argument("--data", default="data/v1")
    p.add_argument("--features", default=",".join(ALL_FEATURES))
    p.add_argument("--lam-ratios", default="1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100")
    p.add_argument("--max-train-frames", type=int, default=None, help="subsample train (seeded)")
    p.add_argument("--max-eval-frames", type=int, default=None, help="subsample val and test (seeded)")
    p.add_argument("--chunk", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0, help="only used for subsampling")
    p.add_argument("--out", type=Path, default=Path("runs/probe"))
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    kinds = a.features.split(",")
    unknown = set(kinds) - set(ALL_FEATURES)
    if unknown:
        p.error(f"unknown feature sets {sorted(unknown)}; choose from {ALL_FEATURES}")
    ratios = [float(r) for r in a.lam_ratios.split(",")]
    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    vq = load_model(a.vqvae, device)
    ae = load_model(a.ae, device) if "ae_ze" in kinds else None

    train = load_split(a.data, "train", device, a.max_train_frames, a.seed)
    val = load_split(a.data, "val", device, a.max_eval_frames, a.seed)
    test = load_split(a.data, "test", device, a.max_eval_frames, a.seed)
    print(f"frames: train {len(train[0])}, val {len(val[0])}, test {len(test[0])}; "
          f"contact share train {train[2].mean():.3f}")

    # Baseline: predict the train mean for every frame.
    mu = train[1].mean(0)
    results = {"mean": {split: summarize(np.broadcast_to(mu, t.shape), t, c)
                        for split, (_, t, c) in [("val", val), ("test", test)]}}
    lam_rows = []

    for kind in kinds:
        t0 = time.time()
        keep = None
        if kind == "onehot":
            keep = used_columns(train_tokens(vq, train[0], a.chunk), vq.num_codes)
            print(f"[onehot] {len(keep)} used (cell, code) columns of {64 * vq.num_codes}")
        feat = Featurizer(kind, vq, ae, keep)
        stats = accumulate(feat, train[0], train[1], a.chunk)
        scale = feature_scale(stats)
        lams = [r * scale for r in ratios]
        print(f"[{kind}] d={stats.xtx.shape[0]}, stats in {time.time() - t0:.0f}s, scale {scale:.3g}")

        sols = []
        for r, lam in zip(ratios, lams):
            sols.append(ridge_solve(stats, lam))
        del stats
        val_preds = predict_all(feat, val[0], [w for w, _ in sols], [b for _, b in sols], a.chunk)
        val_errs = [mean_err(pr, val[1]) for pr in val_preds]
        for r, lam, e in zip(ratios, lams, val_errs):
            lam_rows.append({"features": kind, "lam_ratio": r, "lam": lam, "val_mean_err_px": e})
        best = int(np.argmin(val_errs))
        if best in (0, len(ratios) - 1):
            print(f"[{kind}] WARNING: best lambda is at the edge of the grid (ratio {ratios[best]:g})")

        W, b = sols[best]
        (test_pred,) = predict_all(feat, test[0], [W], [b], a.chunk)
        results[kind] = {
            "d": int(W.shape[0]),
            "lam_ratio": ratios[best],
            "lam": lams[best],
            "val": summarize(val_preds[best], val[1], val[2]),
            "test": summarize(test_pred, test[1], test[2]),
        }
        print(f"[{kind}] lam ratio {ratios[best]:g}: val mean {val_errs[best]:.3f} px, "
              f"test mean {mean_err(test_pred, test[1]):.3f} px ({time.time() - t0:.0f}s)")
        del sols, val_preds

    results["_meta"] = {k: str(v) for k, v in vars(a).items()}
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    with open(a.out / "lambda.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lam_rows[0]) if lam_rows else ["features"])
        w.writeheader()
        w.writerows(lam_rows)

    lines = ["| features | body | subset | mean px | median | p95 | max | < 1 px |", "|---|---|---|---|---|---|---|---|"]
    for kind in ["mean"] + kinds:
        for body in BODIES:
            for subset in ["all", "contact", "no_contact"]:
                s = results[kind]["test"][body][subset]
                if s is None:
                    continue
                lines.append(f"| {kind} | {body} | {subset} | {s['mean']:.3f} | {s['median']:.3f} | "
                             f"{s['p95']:.3f} | {s['max']:.2f} | {s['under_1px']:.3f} |")
    table = "\n".join(lines)
    (a.out / "summary.md").write_text("Test split, lambda chosen on val.\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
