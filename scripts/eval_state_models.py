"""Step 3 evaluation: error against horizon for trained state models and the trivial baselines.

Usage:
    python scripts/eval_state_models.py --seed 0                                  # baselines only
    python scripts/eval_state_models.py --seed 0 --runs runs/state_mlp runs/state_gru

Writes to --out (default runs/state_eval/):
    curves.json          every curve, per split / method / body / contact subset
    horizon.png          position error vs horizon: rows = agent, ball; columns = splits
    horizon_contact.png  ball error vs horizon, windows with vs without an agent-ball contact
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from worldmodel.data.episodes import load_manifest  # noqa: E402
from worldmodel.data.normalize import Normalizer  # noqa: E402
from worldmodel.data.transitions import load_split_states  # noqa: E402
from worldmodel.env.physics import PhysicsConfig  # noqa: E402
from worldmodel.eval.horizon import BASELINES, horizon_curves, make_eval_windows  # noqa: E402
from worldmodel.models.state_dynamics import build_model, rollout  # noqa: E402
from worldmodel.training.device import pick_device, seed_everything  # noqa: E402

# Fixed categorical slots (light-surface palette): a method keeps its colour in every figure.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REPORT_STEPS = [1, 10, 25, 50]


def load_run(run_dir: Path, device):

    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], cfg["hidden"], cfg["num_layers"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return cfg["name"], model, Normalizer.from_state_dict(ckpt["normalizer"]).to(device)


def model_predictor(model, norm, device, batch_size=4096):
    """Wrap a trained model so it has the same (s0, actions) -> states NumPy interface as a baseline."""

    def predict(s0: np.ndarray, actions: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(s0), batch_size):
            s = torch.from_numpy(s0[i : i + batch_size]).to(device)
            a = torch.from_numpy(actions[i : i + batch_size]).to(device)
            out.append(rollout(model, norm, s, a).cpu().numpy())
        return np.concatenate(out)

    return predict


def style_axis(ax):

    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
        
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_horizon(curves, methods, colors, path):

    splits = list(curves)
    fig, axes = plt.subplots(2, len(splits), figsize=(3.2 * len(splits), 5.6), sharex=True, sharey="row",
                             squeeze=False)
    
    fig.patch.set_facecolor(SURFACE)
    for col, split in enumerate(splits):
        for row, body in enumerate(["agent", "ball"]):
            ax = axes[row, col]
            style_axis(ax)
            for m in methods:
                y = np.array(curves[split][m][body]["all"])
                k = np.arange(len(y))
                ax.plot(k[1:], y[1:], color=colors[m], linewidth=2, label=m)  # step 0 is always 0
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(split, fontsize=9, color=INK)
            if col == 0:
                ax.set_ylabel(f"{body} position error (px)", fontsize=8, color=MUTED)
            if row == 1:
                ax.set_xlabel("steps ahead", fontsize=8, color=MUTED)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_contact(curves, methods, colors, path):

    splits = list(curves)
    fig, axes = plt.subplots(1, len(splits), figsize=(3.2 * len(splits), 3.4), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    for ax, split in zip(axes[0], splits):
        style_axis(ax)
        c = curves[split]
        for m in methods:
            for subset, dash in [("no_contact", "-"), ("contact", "--")]:
                y = c[m]["ball"][subset]
                if y is not None:
                    ax.plot(np.arange(1, len(y)), y[1:], dash, color=colors[m], linewidth=2,
                            label=f"{m} ({subset.replace('_', ' ')})")
        n = c[methods[0]]
        ax.set_title(f"{split}\n{n['n_contact']}/{n['n_windows']} windows with contact", fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_xlabel("steps ahead", fontsize=8, color=MUTED)

    axes[0, 0].set_ylabel("ball position error (px)", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/v1"))
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--splits", nargs="+", default=["val", "test", "heldout_jitter", "heldout_long"])
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--stride", type=int, default=10, help="steps between window starts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/state_eval"))
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    cfg = PhysicsConfig(**load_manifest(args.data)["physics_config"])

    predictors = dict(BASELINES)
    for run in args.runs:
        name, model, norm = load_run(run, device)
        predictors[name] = model_predictor(model, norm, device)
    methods = list(predictors)
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}

    curves = {}
    for split in args.splits:
        states, actions = load_split_states(args.data, split)
        s0, acts, true = make_eval_windows(states, actions, args.horizon, args.stride)
        curves[split] = {}
        for m, predict in predictors.items():
            c = horizon_curves(predict(s0, acts), true, cfg)
            curves[split][m] = c
            row = "  ".join(f"k={k}: {c['agent']['all'][k]:6.2f} / {c['ball']['all'][k]:6.2f}"
                            for k in REPORT_STEPS if k <= args.horizon)
            print(f"{split:15s} {m:15s} agent / ball px   {row}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "curves.json").write_text(json.dumps(
        {"horizon": args.horizon, "stride": args.stride, "data": str(args.data), "curves": curves}, indent=1))
    plot_horizon(curves, methods, colors, args.out / "horizon.png")
    plot_contact(curves, methods, colors, args.out / "horizon_contact.png")
    print(f"wrote curves.json, horizon.png, horizon_contact.png to {args.out}")


if __name__ == "__main__":
    main()
