"""Step 6 diagnosis: is the rollout error a bias that adds up, or scatter? (worldmodel/eval/drift.py)

Usage:
    python -u scripts/drift_anatomy.py --rollouts-only     # greedy rollouts, cached in --out (~15 min)
    python -u scripts/drift_anatomy.py                     # the analysis (reuses the cached rollouts)

Rollouts are the D36 protocol (burn-in 8, horizon 50, val windows), the same as eval_token_models.py; the
predicted positions are cached as preds_<run name>.npz so the analysis can be re-run in seconds.

summary.md, per model, body and subset (all windows / no contact), at k = 1, 2, 3, 5, 8, 10, 15, 25, 50:
    total along mean / median   signed bias of the built-up error along the current true motion (> 0 ahead)
    total |along| med, |across| med   size of the error along vs across the motion
    step along mean             bias added by step k alone (px/step)
    sum step along              the step means added up to k: if it tracks "total along mean" while the
                                motion keeps its direction, the built-up error is the per-step bias added up
    n                           windows with a defined direction at k (the object moves >= min_norm px)
drift.png: against k, the bias (total along mean) and the sizes (|along| and |across| medians, same scale).
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from worldmodel.data.episodes import load_manifest  # noqa: E402
from worldmodel.data.tokens import load_split_tokens  # noqa: E402
from worldmodel.data.transitions import load_split_states  # noqa: E402
from worldmodel.env.physics import PhysicsConfig  # noqa: E402
from worldmodel.eval.drift import drift_components  # noqa: E402
from worldmodel.eval.horizon import contact_mask_from_states  # noqa: E402
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer, make_burn_in_windows, token_rollout_states  # noqa: E402
from worldmodel.training.device import pick_device, seed_everything  # noqa: E402

KS = [1, 2, 3, 5, 8, 10, 15, 25, 50]
DEFAULT_RUNS = ["runs/token_transformer_corrupt_control_p2", "runs/token_gru_corrupt_s1"]


def windows(a):
    states, actions = load_split_states(a.data, a.split)
    tokens = load_split_tokens(a.tokens, a.split, expected_sha256=a.tokenizer_sha256)
    return make_burn_in_windows(tokens, states, actions, 8, 50, 10)


def rollouts(a, w):
    device = pick_device(a.device)
    tokenizer = load_tokenizer(a.tokenizer, device)
    for run in a.runs:
        path = a.out / f"preds_{run.name}.npz"
        if path.exists():
            print(f"{run.name}: cached in {path}")
            continue
        cfg, step, model = load_token_run(run / "model_best.pt", device)
        assert cfg["tokenizer_sha256"] == a.tokenizer_sha256
        t = time.time()
        pred = token_rollout_states(model, tokenizer, w, device, batch=a.batch)
        np.savez_compressed(path, pred=pred, true=w["true"], step=step, split=a.split)
        print(f"{run.name} (step {step}): {len(pred)} rollouts in {time.time() - t:.0f}s -> {path}", flush=True)


def stats(comp, rows):
    """Per-k statistics of one body's components over the windows in `rows`."""
    (along, across), (s_along, _) = comp["total"], comp["step"]
    along, across, s_along = along[rows], across[rows], s_along[rows]
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (k = 0)
            step_mean = np.nanmean(s_along, 0)
            return {
                "along_mean": np.nanmean(along, 0), "along_median": np.nanmedian(along, 0),
                "abs_along_median": np.nanmedian(np.abs(along), 0), "across_median": np.nanmedian(across, 0),
                "step_along_mean": step_mean, "sum_step_along": np.nancumsum(step_mean),
                "n": np.isfinite(along).sum(0),
            }


def analyse(a, w):
    phys = PhysicsConfig(**load_manifest(a.data)["physics_config"])
    contact = contact_mask_from_states(w["true"], phys).any(1)
    subsets = {"all": np.ones(len(contact), bool), "no_contact": ~contact}
    results, lines = {}, [f"# Drift anatomy ({a.split}, {len(contact)} windows, {int(contact.sum())} with contact, "
                          f"min_norm {a.min_norm} px)", ""]
    cols = ["along_mean", "along_median", "abs_along_median", "across_median", "step_along_mean", "sum_step_along", "n"]
    for run in a.runs:
        z = np.load(a.out / f"preds_{run.name}.npz")
        assert np.array_equal(z["true"], w["true"]), f"{run.name}: cached rollouts are for other windows"
        comp = drift_components(z["pred"], z["true"], a.min_norm)
        results[run.name] = {}
        for body in ("agent", "ball"):
            for sub, rows in subsets.items():
                s = stats(comp[body], rows)
                results[run.name][f"{body}/{sub}"] = {k: v.tolist() for k, v in s.items()}
                lines += [f"## {run.name} (step {int(z['step'])}): {body}, {sub}", "",
                          "| k | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
                lines += [f"| {k} | " + " | ".join(f"{s[c][k]:.0f}" if c == "n" else f"{s[c][k]:+.3f}" if "mean" in c
                                                   or c in ("along_median", "sum_step_along") else f"{s[c][k]:.3f}"
                                                   for c in cols) + " |" for k in KS]
                lines.append("")
    (a.out / "summary.md").write_text("\n".join(lines))
    (a.out / "drift.json").write_text(json.dumps(results))

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for row, body in enumerate(("agent", "ball")):
        for run in a.runs:
            s = results[run.name][f"{body}/all"]
            k = np.arange(1, len(s["along_mean"]))
            axes[row, 0].plot(k, s["along_mean"][1:], label=run.name)
            axes[row, 1].plot(k, s["abs_along_median"][1:], label=run.name)
            axes[row, 2].plot(k, s["across_median"][1:], label=run.name)
        axes[row, 2].sharey(axes[row, 1])
        axes[row, 0].axhline(0, color="grey", linewidth=0.8)
        axes[row, 0].set_ylabel(f"{body}: mean along (px, > 0 ahead)")
        axes[row, 1].set_ylabel(f"{body}: median |along| (px)")
        axes[row, 2].set_ylabel(f"{body}: median |across| (px)")
    axes[0, 0].set_title("bias", fontsize=10)
    axes[0, 1].set_title("size along the motion", fontsize=10)
    axes[0, 2].set_title("size across the motion", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("steps ahead")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out / "drift.png", dpi=150)
    print(f"wrote summary.md, drift.json, drift.png to {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", default=[Path(r) for r in DEFAULT_RUNS])
    p.add_argument("--split", default="val")
    p.add_argument("--data", default="data/v2")
    p.add_argument("--tokens", default="data/v2_tokens")
    p.add_argument("--tokenizer", default="runs/tokenizer_v1/model.pt")
    p.add_argument("--tokenizer-sha256", default="172192c55925")
    p.add_argument("--min-norm", type=float, default=0.25)
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--rollouts-only", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/drift_anatomy"))
    a = p.parse_args()
    seed_everything(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    w = windows(a)
    rollouts(a, w)
    if not a.rollouts_only:
        analyse(a, w)


if __name__ == "__main__":
    main()
