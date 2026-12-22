"""Step 5 evaluation: rollout error against horizon for token models, next to the state models and
the trivial baselines, on exactly the same windows.

Usage:
    python scripts/eval_token_models.py --runs runs/token_gru_fact_relu_v2_60k \
        --state-runs runs/state_mlp runs/state_gru

Windows (agreed 2026-12-16): the D18 windows (horizon 50, a start t0 every 10 steps) whose t0 leaves
room for a burn-in of C = 8 true frames, i.e. t0 = 10, 20, ..., 150: 15 per episode, 1500 per split.
At t0 every method knows the present:
    state models / baselines: the true state s0 = states[t0] (velocity included)
    token models:             the true tokens of frames t0-C+1 .. t0 (velocity must be inferred)
and every method then gets the true actions t0 .. t0+H-1 and never sees the truth again.
Token predictions become positions by decode + palette centroid (`object_positions`, D28), and every
method's positions are scored against the TRUE STATES with `horizon_summary`.

Methods:
    zero_motion, const_velocity   D18 baselines
    <state run names>             step 3 state models (`rollout`)
    tokenizer_floor               the TRUE future tokens, decoded: the error a perfect token model
                                  would still have (tokenizer noise, ~0.12 px). Lower bound for
                                  every token model.
    <token run names>             `imagine` with argmax feedback (greedy)
    <name> T=<t> [p=<p>]          transformer runs only, with --temperatures: sampled rollouts, --samples
                                  per window, stacked as extra windows (the true states repeated), so
                                  medians and rates are over windows x samples. Each sample's median is
                                  also printed, to show the sampling noise.

Writes to --out (default runs/token_eval/):
    curves.json        every summary, per split / method (horizon_summary output)
    summary.md         tables at k = 1, 10, 25, 50: median / mean / missing / diverged per body, and how often a
                       lost ball comes back, by the step it was lost at
    horizon.png        median error vs horizon (rows agent / ball; columns splits)
    diverged.png       fraction of windows diverged by step k
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from worldmodel.data.episodes import load_manifest  # noqa: E402
from worldmodel.data.tokens import load_split_tokens  # noqa: E402
from worldmodel.data.transitions import load_split_states  # noqa: E402
from worldmodel.env.physics import PhysicsConfig  # noqa: E402
from worldmodel.eval.horizon import BASELINES, horizon_summary  # noqa: E402
from worldmodel.eval.token_rollout import (  # noqa: E402
    RECOVERY_BUCKETS,
    ball_recovery_buckets,
    floor_states,
    load_token_run,
    load_tokenizer,
    make_burn_in_windows,
    token_rollout_states,
)
from worldmodel.models.token_transformer import TokenTransformer  # noqa: E402
from worldmodel.training.device import pick_device, seed_everything  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_state_eval = _load_script("eval_state_models")
PALETTE, INK, MUTED, SURFACE = _state_eval.PALETTE, _state_eval.INK, _state_eval.MUTED, _state_eval.SURFACE
style_axis = _state_eval.style_axis
REPORT_STEPS = [1, 10, 25, 50]
BODIES = ["agent", "ball"]


def plot_curves(curves, methods, colors, stat, path, ylabel, log):
    splits = list(curves)
    fig, axes = plt.subplots(2, len(splits), figsize=(3.4 * len(splits), 5.6), sharex=True, sharey="row",
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for col, split in enumerate(splits):
        for row, body in enumerate(BODIES):
            ax = axes[row, col]
            style_axis(ax)
            for m in methods:
                y = np.array(curves[split][m][body]["all"][stat])
                ax.plot(np.arange(1, len(y)), y[1:], "--" if m == "tokenizer_floor" else "-", color=colors[m],
                        linewidth=1.5 if m == "tokenizer_floor" else 2, label=m)
            if log:
                ax.set_yscale("log")
            if row == 0:
                ax.set_title(split, fontsize=9, color=INK)
            if col == 0:
                ax.set_ylabel(f"{body} {ylabel}", fontsize=8, color=MUTED)
            if row == 1:
                ax.set_xlabel("steps ahead", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 4), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def summary_table(curves, methods, horizon) -> str:
    steps = [k for k in REPORT_STEPS if k <= horizon]
    lines = []
    for split, by_method in curves.items():
        n = by_method[methods[0]]
        lines += [f"## {split} ({n['n_windows']} windows, {n['n_contact']} with contact)", ""]
        for body in BODIES:
            head = " | ".join(f"k={k} med / mean / miss / div" for k in steps)
            lines += [f"### {body}", "", f"| method | {head} |", "|---" * (len(steps) + 1) + "|"]
            for m in methods:
                s = by_method[m][body]["all"]
                cells = " | ".join(f"{s['median'][k]:.2f} / {s['mean'][k]:.2f} / {s['missing'][k]:.3f} / "
                                   f"{s['diverged'][k]:.3f}" for k in steps)
                lines.append(f"| {m} | {cells} |")
            lines.append("")
        lines += ["### ball back within 10 steps / first lost at step", "",
                  "| method | " + " | ".join(b.replace("_", "-") for b in RECOVERY_BUCKETS) + " |",
                  "|---" * (len(RECOVERY_BUCKETS) + 1) + "|"]
        for m in methods:
            r = by_method[m]["ball_recovery"]
            lines.append(f"| {m} | " + " | ".join(f"{r[f'back_{b}']} / {r[f'lost_{b}']}" for b in RECOVERY_BUCKETS) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="*", default=[], help="token model run dirs")
    p.add_argument("--checkpoint", default="model_best.pt")
    p.add_argument("--state-runs", type=Path, nargs="*", default=[])
    p.add_argument("--data", type=Path, default=Path("data/v2"))
    p.add_argument("--tokens", type=Path, default=Path("data/v2_tokens"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--tokenizer-sha256", default="172192c55925")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--burn-in", type=int, default=8)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--threshold-agent", type=float, default=10.0, help="px; 2 x agent radius")
    p.add_argument("--threshold-ball", type=float, default=8.0, help="px; 2 x ball radius")
    p.add_argument("--persist", type=int, default=3)
    p.add_argument("--batch", type=int, default=500, help="windows per imagine call")
    p.add_argument("--chunk", type=int, default=4096, help="frames per decode call")
    p.add_argument("--temperatures", type=float, nargs="*", default=[],
                   help="also run sampled rollouts of transformer runs at these temperatures")
    p.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling for the sampled rollouts")
    p.add_argument("--samples", type=int, default=3, help="sampled rollouts per window")
    p.add_argument("--no-greedy", action="store_true", help="skip the greedy rollouts of token runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/token_eval"))
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    cfg = PhysicsConfig(**load_manifest(args.data)["physics_config"])
    threshold = {"agent": args.threshold_agent, "ball": args.threshold_ball}
    tokenizer = load_tokenizer(args.tokenizer / "model.pt", device)

    state_models = [_state_eval.load_run(r, device) for r in args.state_runs]
    token_models = []
    for r in args.runs:
        tcfg, step, model = load_token_run(r / args.checkpoint, device)
        assert tcfg["tokenizer_sha256"] == args.tokenizer_sha256, f"{r} was trained on another tokenizer"
        token_models.append((tcfg["name"], model))
        print(f"{tcfg['name']}: {args.checkpoint} from step {step}")

    curves = {}
    for split in args.splits:
        states, actions = load_split_states(args.data, split)
        tokens = load_split_tokens(args.tokens, split, expected_sha256=args.tokenizer_sha256)
        w = make_burn_in_windows(tokens, states, actions, args.burn_in, args.horizon, args.stride)
        print(f"{split}: {len(w['s0'])} windows, starts {w['starts'][0]}..{w['starts'][-1]}")

        preds = {m: f(w["s0"], w["actions"]) for m, f in BASELINES.items()}
        for name, model, norm in state_models:
            preds[name] = _state_eval.model_predictor(model, norm, device)(w["s0"], w["actions"])
        preds["tokenizer_floor"] = floor_states(tokenizer, w, device, args.chunk)
        truth = {}
        for name, model in token_models:
            if not args.no_greedy:
                t = time.time()
                preds[name] = token_rollout_states(model, tokenizer, w, device, args.batch, args.chunk)
                print(f"  {name}: rollouts + decode in {time.time() - t:.0f}s")
            if not isinstance(model, TokenTransformer):
                continue
            for temp in args.temperatures:
                label = f"{name} T={temp:g}" + (f" p={args.top_p:g}" if args.top_p < 1 else "")
                runs = []
                for i in range(args.samples):
                    t = time.time()
                    g = torch.Generator(device=device).manual_seed(args.seed * 1000 + i)
                    extra = {"top_p": args.top_p} if args.top_p < 1 else {}
                    runs.append(token_rollout_states(model, tokenizer, w, device, args.batch, args.chunk,
                                                     temperature=temp, generator=g, **extra))
                    one = horizon_summary(runs[-1], w["true"], cfg, threshold, persist=args.persist)
                    print(f"  {label} sample {i}: {time.time() - t:.0f}s | median ball k=25 "
                          f"{one['ball']['all']['median'][25]:.2f} k=50 {one['ball']['all']['median'][50]:.2f} | "
                          f"ball missing k=50 {one['ball']['all']['missing'][50]:.3f}", flush=True)
                preds[label] = np.concatenate(runs)
                truth[label] = np.concatenate([w["true"]] * args.samples)

        curves[split] = {}
        for m, pred in preds.items():
            s = horizon_summary(pred, truth.get(m, w["true"]), cfg, threshold, persist=args.persist)
            s["ball_recovery"] = ball_recovery_buckets(pred)
            curves[split][m] = s
            row = "  ".join(f"k={k}: {s['agent']['all']['median'][k]:6.2f} / {s['ball']['all']['median'][k]:6.2f}"
                            for k in REPORT_STEPS if k <= args.horizon)
            div = s["ball"]["all"]["diverged"][args.horizon]
            print(f"{split:6s} {m:28s} median agent / ball px  {row}   ball diverged {div:.2f}")

    methods = list(curves[args.splits[0]])
    # The floor is a reference line, not a method: grey dashed, so the slots go to real methods.
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(m for m in methods if m != "tokenizer_floor")}
    colors["tokenizer_floor"] = MUTED
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "curves.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "curves": curves}, indent=1))
    (args.out / "summary.md").write_text(summary_table(curves, methods, args.horizon))
    plot_curves(curves, methods, colors, "median", args.out / "horizon.png", "median position error (px)", True)
    plot_curves(curves, methods, colors, "diverged", args.out / "diverged.png", "fraction diverged", False)
    print(f"wrote curves.json, summary.md, horizon.png, diverged.png to {args.out}")


if __name__ == "__main__":
    main()
