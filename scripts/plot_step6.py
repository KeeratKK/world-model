"""README figures for the transformer vs GRU comparison (step 6).

Usage:
    python scripts/plot_step6.py --eval runs/token_eval_step6 --rollouts runs/bootstrap_test --out assets

Reads curves.json (scripts/eval_token_models.py) and the per-window rollouts that
scripts/bootstrap_compare.py uses. Writes to --out:
    horizon.png    median position error against steps ahead on one split, agent and ball
    lead_ci.png    transformer minus GRU median error at every step, with the paired-bootstrap 95% interval
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from bootstrap_compare import load_errors  # noqa: E402
from eval_state_models import INK, MUTED, SURFACE, style_axis  # noqa: E402

from worldmodel.data.episodes import load_manifest  # noqa: E402
from worldmodel.eval.bootstrap import paired_bootstrap  # noqa: E402

BODIES = ("agent", "ball")
BLUE, ORANGE = "#2a78d6", "#eb6834"


def new_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, body in zip(axes, BODIES):
        style_axis(ax)
        ax.set_title(body, fontsize=10, color=INK)
        ax.set_xlabel("steps ahead", fontsize=9, color=MUTED)
        ax.set_xlim(0, 51)
    return fig, axes


def plot_horizon(curves, split, gru, transformer, path):
    # (method, label, colour, style): the two models in colour, everything else is a grey reference.
    lines = [("zero_motion", "object never moves", "#a09f9a", "-"),
             (gru, "token GRU", ORANGE, "-"),
             (transformer, "token transformer", BLUE, "-"),
             ("state_mlp", "state MLP (sees true state)", "#a09f9a", "--"),
             ("tokenizer_floor", "tokenizer floor", "#a09f9a", ":")]
    fig, axes = new_figure()
    for ax, body in zip(axes, BODIES):
        for method, label, color, style in lines:
            y = np.array(curves[split][method][body]["all"]["median"])  # index = k, 0 is the last true frame
            ax.plot(np.arange(1, len(y)), y[1:], style, color=color, linewidth=2, label=label)
        ax.set_yscale("log")
    axes[0].set_ylabel("median position error (px, log scale)", fontsize=9, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_lead(err_t, err_g, resamples, seed, path):
    fig, axes = new_figure()
    for ax, body in zip(axes, BODIES):
        steps = np.arange(1, err_t[body].shape[-1])
        rs = [paired_bootstrap(err_t[body][:, :, k], err_g[body][:, :, k], resamples, seed=seed) for k in steps]
        diff, lo, hi = (np.array([r[key] for r in rs]) for key in ("diff", "lo", "hi"))
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.fill_between(steps, lo, hi, color=BLUE, alpha=0.2, linewidth=0, label="95% interval")
        ax.plot(steps, diff, color=BLUE, linewidth=2, label="transformer minus GRU")
        ties = steps[(lo <= 0) & (hi >= 0)]
        print(f"{body}: interval includes 0 at k = {ties.tolist()}")
    axes[0].set_ylabel("difference in median error (px)\nbelow 0: transformer better", fontsize=9, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", type=Path, default=Path("runs/token_eval_step6"))
    p.add_argument("--rollouts", type=Path, default=Path("runs/bootstrap_test"))
    p.add_argument("--transformer", default="token_transformer_parallel_rollout_control")
    p.add_argument("--gru", default="token_gru_corrupt_s1")
    p.add_argument("--data", default="data/v2")
    p.add_argument("--split", default="test")
    p.add_argument("--resamples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("assets"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    curves = json.loads((a.eval / "curves.json").read_text())["curves"]
    plot_horizon(curves, a.split, a.gru, a.transformer, a.out / "horizon.png")

    E = len(load_manifest(a.data)["splits"][a.split]["files"])
    err_t, true_t, split_t = load_errors(a.rollouts / f"preds_{a.transformer}.npz", E)
    err_g, true_g, split_g = load_errors(a.rollouts / f"preds_{a.gru}.npz", E)
    assert split_t == split_g == a.split and np.array_equal(true_t, true_g), "rollouts are for other windows"
    plot_lead(err_t, err_g, a.resamples, a.seed, a.out / "lead_ci.png")


if __name__ == "__main__":
    main()
