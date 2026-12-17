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
    <token run names>             `imagine` with argmax feedback

Writes to --out (default runs/token_eval/):
    curves.json        every summary, per split / method (horizon_summary output)
    summary.md         tables at k = 1, 10, 25, 50: median / mean / missing / diverged per body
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
from worldmodel.data.tokens import load_codebook, load_split_tokens  # noqa: E402
from worldmodel.data.transitions import load_split_states  # noqa: E402
from worldmodel.env.physics import PhysicsConfig  # noqa: E402
from worldmodel.eval.horizon import BASELINES, horizon_summary  # noqa: E402
from worldmodel.eval.recon import object_positions  # noqa: E402
from worldmodel.models.autoencoder import to_image  # noqa: E402
from worldmodel.models.token_dynamics import TokenGRU, imagine  # noqa: E402
from worldmodel.training.device import pick_device, seed_everything  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_state_eval = _load_script("eval_state_models")
_inspect = _load_script("inspect_recon")
PALETTE, INK, MUTED, SURFACE = _state_eval.PALETTE, _state_eval.INK, _state_eval.MUTED, _state_eval.SURFACE
style_axis = _state_eval.style_axis
REPORT_STEPS = [1, 10, 25, 50]
BODIES = ["agent", "ball"]


def make_burn_in_windows(tokens, states, actions, burn_in, horizon, stride):
    """D18 windows whose start t0 >= burn_in - 1, ordered by start time, then episode.

    Returns dict of NumPy arrays:
        context (M, C, 8, 8)    tokens of frames t0-C+1 .. t0
        tok_actions (M, C-1+H)  actions t0-C+1 .. t0+H-1 (the burn-in transitions, then the rollout)
        future (M, H, 8, 8)     true tokens of frames t0+1 .. t0+H (tokenizer_floor only)
        s0 (M, 8), actions (M, H), true (M, H+1, 8)  as make_eval_windows
    """
    T = actions.shape[1]
    C, H = burn_in, horizon
    starts = [t for t in range(0, T - H + 1, stride) if t >= C - 1]
    parts = {k: [] for k in ["context", "tok_actions", "future", "s0", "actions", "true"]}
    for t0 in starts:
        parts["context"].append(tokens[:, t0 - C + 1 : t0 + 1])
        parts["tok_actions"].append(actions[:, t0 - C + 1 : t0 + H])
        parts["future"].append(tokens[:, t0 + 1 : t0 + H + 1])
        parts["s0"].append(states[:, t0])
        parts["actions"].append(actions[:, t0 : t0 + H])
        parts["true"].append(states[:, t0 : t0 + H + 1])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["starts"] = starts
    return out


def load_token_run(run_dir: Path, checkpoint: str, device):
    ckpt = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = TokenGRU(load_codebook(cfg["tokenizer"]), hidden=cfg["hidden"], num_layers=cfg["num_layers"],
                     input_mode=cfg["input_mode"], head=cfg["head"], head_dim=cfg["head_dim"],
                     head_act=cfg["head_act"])
    model.load_state_dict(ckpt["model"])
    return cfg, ckpt.get("step"), model.to(device).eval()


@torch.no_grad()
def positions_from_tokens(tokenizer, tokens: torch.Tensor, chunk: int) -> np.ndarray:
    """(N, 8, 8) tokens on the device -> (N, 2, 2) decoded positions (NaN = object missing)."""
    out = [object_positions(to_image(tokenizer.decode_indices(tokens[i : i + chunk]))).cpu()
           for i in range(0, len(tokens), chunk)]
    return torch.cat(out).numpy()


def positions_to_states(pos: np.ndarray) -> np.ndarray:
    """(M, H+1, 2, 2) positions -> (M, H+1, 8) states with NaN velocities (horizon_summary reads
    only the positions)."""
    s = np.full(pos.shape[:2] + (8,), np.nan, dtype=np.float32)
    s[..., 0:2], s[..., 4:6] = pos[..., 0, :], pos[..., 1, :]
    return s


def token_rollout_states(model, tokenizer, w, device, batch, chunk) -> np.ndarray:
    """imagine on every window, then decode. k = 0 is the decoded last context frame."""
    context = torch.from_numpy(w["context"]).long().to(device)
    acts = torch.from_numpy(w["tok_actions"]).long().to(device)
    preds = torch.cat([imagine(model, context[i : i + batch], acts[i : i + batch])
                       for i in range(0, len(context), batch)])  # (M, H, 8, 8)
    frames = torch.cat([context[:, -1:], preds], dim=1)  # (M, H+1, 8, 8)
    M, H1 = frames.shape[:2]
    pos = positions_from_tokens(tokenizer, frames.reshape(M * H1, 8, 8), chunk).reshape(M, H1, 2, 2)
    return positions_to_states(pos)


def floor_states(tokenizer, w, device, chunk) -> np.ndarray:
    frames = torch.from_numpy(np.concatenate([w["context"][:, -1:], w["future"]], axis=1)).long().to(device)
    M, H1 = frames.shape[:2]
    pos = positions_from_tokens(tokenizer, frames.reshape(M * H1, 8, 8), chunk).reshape(M, H1, 2, 2)
    return positions_to_states(pos)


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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/token_eval"))
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    cfg = PhysicsConfig(**load_manifest(args.data)["physics_config"])
    threshold = {"agent": args.threshold_agent, "ball": args.threshold_ball}
    tokenizer = _inspect.load_model(args.tokenizer, device)

    state_models = [_state_eval.load_run(r, device) for r in args.state_runs]
    token_models = []
    for r in args.runs:
        tcfg, step, model = load_token_run(r, args.checkpoint, device)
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
        for name, model in token_models:
            t = time.time()
            preds[name] = token_rollout_states(model, tokenizer, w, device, args.batch, args.chunk)
            print(f"  {name}: rollouts + decode in {time.time() - t:.0f}s")

        curves[split] = {}
        for m, pred in preds.items():
            s = horizon_summary(pred, w["true"], cfg, threshold, persist=args.persist)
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
