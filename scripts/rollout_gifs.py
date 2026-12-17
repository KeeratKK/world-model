"""Side-by-side GIFs of real vs imagined rollouts: the visual check on the token world models.

Usage:
    python scripts/rollout_gifs.py --runs runs/token_gru_fact_relu_v2_60k runs/token_gru_corrupt_s1 \
        --labels "GRU teacher-forced" "GRU corrupted" --split test --out runs/rollout_gifs

For each chosen window: 8 true context frames (the burn-in, what the model reads), then H frames
imagined from the same actions the real episode took. No simulator runs during imagination.

Columns: real (rendered from the TRUE states) | per model: imagined (decoded tokens) and diff.
Diff panel: the real frame's objects, dimmed where the model agrees; GREEN = real object pixels the
model did not draw (missed), MAGENTA = pixels the model drew where the real frame has something else
(ghost / misplaced). The footer shows each model's centroid error in px (agent / ball) at this step.

Window choice (fixed rule, not cherry-picked), scored by the LAST model in --runs (ball error at
k=25, capped, missing = the cap, as horizon_summary): `--num-random` seeded random windows, the one
closest to the median, a random window whose true trajectory has an agent-ball contact, and the
worst. The picks and their scores go to <out>/index.md.

Outputs per window: <name>.gif and <name>_strip.png (rows = real + each model's imagination, columns
= k in --strip-steps; for the README).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from worldmodel.data import load_manifest  # noqa: E402
from worldmodel.data.stats import contact_mask_from_states  # noqa: E402
from worldmodel.data.tokens import load_split_tokens  # noqa: E402
from worldmodel.data.transitions import load_split_states  # noqa: E402
from worldmodel.env.physics import PhysicsConfig, State  # noqa: E402
from worldmodel.env.render import AGENT_COLOR, BACKGROUND_COLOR, BALL_COLOR, render  # noqa: E402
from worldmodel.eval.horizon import MAX_ERR_PX  # noqa: E402
from worldmodel.eval.recon import object_positions, palette_classes  # noqa: E402
from worldmodel.eval.token_rollout import (  # noqa: E402
    load_token_run,
    load_tokenizer,
    make_burn_in_windows,
    token_rollout_states,
)
from worldmodel.models.autoencoder import to_image  # noqa: E402
from worldmodel.models.token_dynamics import imagine  # noqa: E402
from worldmodel.training.device import pick_device, seed_everything  # noqa: E402

ACTION_NAMES = ["none", "up", "down", "left", "right"]
CLASS_COLORS = np.array([BACKGROUND_COLOR, AGENT_COLOR, BALL_COLOR], dtype=np.float32)
MISSED, GHOST = (0, 220, 0), (255, 0, 255)
GAP, HEADER, FOOTER = 6, 22, 58


def state_from_vector(v: np.ndarray) -> State:
    return State(v[0:2].astype(np.float64), v[2:4].astype(np.float64), v[4:6].astype(np.float64),
                 v[6:8].astype(np.float64))


@torch.no_grad()
def decode_frames(tokenizer, tokens: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(N, 8, 8) tokens -> (N, 64, 64, 3) uint8 images and (N, 2, 2) positions (NaN = missing)."""
    img = to_image(tokenizer.decode_indices(tokens))
    pos = object_positions(img).cpu().numpy()
    return (img.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8), pos


def diff_panel(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    """(64, 64, 3) uint8 pair -> the diff panel described in the module docstring."""
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255  # noqa: E731
    cr, ci = palette_classes(to_t(real))[0].numpy(), palette_classes(to_t(imag))[0].numpy()
    out = CLASS_COLORS[cr].copy()
    out[cr > 0] = 0.45 * out[cr > 0] + 0.55 * CLASS_COLORS[0]  # agreement: dimmed object colour
    out[(cr != ci) & (cr > 0)] = MISSED
    out[(cr != ci) & (ci > 0)] = GHOST
    return out.astype(np.uint8)


def capped_error(pred_pos: np.ndarray, true_xy: np.ndarray) -> np.ndarray:
    """Distance with missing (NaN) -> MAX_ERR_PX, capped at MAX_ERR_PX (as horizon_summary)."""
    d = np.linalg.norm(pred_pos - true_xy, axis=-1)
    return np.minimum(np.where(np.isnan(d), MAX_ERR_PX, d), MAX_ERR_PX)


def pick_windows(score: np.ndarray, contact: np.ndarray, num_random: int, seed: int) -> list[tuple[str, int]]:
    rng = np.random.default_rng(seed)
    picks = [(f"random{j}", int(i)) for j, i in enumerate(rng.choice(len(score), num_random, replace=False))]
    picks.append(("median", int(np.argmin(np.abs(score - np.median(score))))))
    picks.append(("contact", int(rng.choice(np.flatnonzero(contact)))))
    picks.append(("worst", int(np.argmax(score))))
    return picks


def load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def compose(real, models, labels, title, lines, upscale, font) -> Image.Image:
    """One GIF frame: real panel, then (imagined, diff) per model, with header and footer text."""
    panels = [real] + [p for m in models for p in m]
    names = ["real"] + [n for lab in labels for n in (lab, f"{lab}: diff")]
    s = 64 * upscale
    W = len(panels) * s + (len(panels) - 1) * GAP
    canvas = Image.new("RGB", (W, HEADER + s + FOOTER), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for j, (p, name) in enumerate(zip(panels, names)):
        x = j * (s + GAP)
        canvas.paste(Image.fromarray(p).resize((s, s), Image.NEAREST), (x, HEADER))
        draw.text((x + 4, 3), name, fill=(0, 0, 0), font=font)
    draw.text((4, HEADER + s + 3), title, fill=(0, 0, 0), font=font)
    for j, line in enumerate(lines):  # under each model's imagined panel
        draw.text(((2 * j + 1) * (s + GAP) + 4, HEADER + s + 21), line, fill=(0, 0, 0), font=font)
    draw.text((4, HEADER + s + 39), "diff: green = real object the model missed, magenta = drawn where it "
              "shouldn't be", fill=(90, 90, 90), font=font)
    return canvas


def strip(real_frames, imag_frames, labels, steps, C, upscale, font) -> Image.Image:
    """Rows: real, then each model; columns: k in steps (k = 0 is the last context frame)."""
    s, lw = 64 * upscale, 150
    rows = [("real", real_frames)] + list(zip(labels, imag_frames))
    canvas = Image.new("RGB", (lw + len(steps) * (s + GAP), HEADER + len(rows) * (s + GAP)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, k in enumerate(steps):
        draw.text((lw + c * (s + GAP) + 4, 3), f"k = {k}", fill=(0, 0, 0), font=font)
    for r, (name, frames) in enumerate(rows):
        y = HEADER + r * (s + GAP)
        draw.text((4, y + s // 2 - 8), name, fill=(0, 0, 0), font=font)
        for c, k in enumerate(steps):
            canvas.paste(Image.fromarray(frames[C - 1 + k]).resize((s, s), Image.NEAREST), (lw + c * (s + GAP), y))
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="token model run dirs; the LAST picks windows")
    p.add_argument("--labels", nargs="*", default=None, help="display names, one per run (default: run names)")
    p.add_argument("--checkpoint", default="model_best.pt")
    p.add_argument("--data", type=Path, default=Path("data/v2"))
    p.add_argument("--tokens", type=Path, default=Path("data/v2_tokens"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--tokenizer-sha256", default="172192c55925")
    p.add_argument("--split", default="test")
    p.add_argument("--burn-in", type=int, default=8)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--select-k", type=int, default=25, help="window score: ball error at this step")
    p.add_argument("--num-random", type=int, default=2)
    p.add_argument("--strip-steps", type=int, nargs="+", default=[0, 5, 10, 25, 50])
    p.add_argument("--upscale", type=int, default=4)
    p.add_argument("--frame-ms", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/rollout_gifs"))
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    cfg = PhysicsConfig(**load_manifest(args.data)["physics_config"])
    tokenizer = load_tokenizer(args.tokenizer / "model.pt", device)
    font = load_font(14)

    models, labels = [], []
    for j, r in enumerate(args.runs):
        tcfg, step, model = load_token_run(r / args.checkpoint, device)
        assert tcfg["tokenizer_sha256"] == args.tokenizer_sha256, f"{r} was trained on another tokenizer"
        models.append(model)
        labels.append(args.labels[j] if args.labels else tcfg["name"])
        print(f"{labels[-1]}: {r / args.checkpoint} (step {step})")

    states, actions = load_split_states(args.data, args.split)
    tokens = load_split_tokens(args.tokens, args.split, expected_sha256=args.tokenizer_sha256)
    w = make_burn_in_windows(tokens, states, actions, args.burn_in, args.horizon, args.stride)
    E, C, H, k = len(states), args.burn_in, args.horizon, args.select_k

    # Score every window with the last model (the one being shown off): ball error at k, capped.
    pred = token_rollout_states(models[-1], tokenizer, w, device)
    score = capped_error(pred[:, k, 4:6], w["true"][:, k, 4:6])
    contact = contact_mask_from_states(w["true"], cfg).any(axis=1)
    picks = pick_windows(score, contact, args.num_random, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    index = [f"# Rollout GIFs: {args.split}", "",
             f"Models: {', '.join(labels)}. Windows scored by {labels[-1]}: ball error at k={k} "
             f"(median over {len(score)} windows: {np.median(score):.2f} px).", "",
             "| file | window | episode | t0 | contact | " + " | ".join(f"{lab} ball k={k}" for lab in labels) + " |",
             "|---" * (5 + len(labels)) + "|"]

    for name, i in picks:
        ep, t0 = i % E, w["starts"][i // E]
        true_states = states[ep, t0 - C + 1 : t0 + H + 1]  # (C + H, 8): context, then the future
        real = [render(state_from_vector(v), cfg) for v in true_states]
        ctx = torch.from_numpy(w["context"][i : i + 1]).long().to(device)
        acts = torch.from_numpy(w["tok_actions"][i : i + 1]).long().to(device)

        imag_frames, errs = [], []
        for model in models:
            seq = torch.cat([ctx, imagine(model, ctx, acts)], dim=1)[0]  # (C + H, 8, 8)
            frames, pos = decode_frames(tokenizer, seq)
            imag_frames.append(frames)
            errs.append(np.stack([capped_error(pos[:, 0], true_states[:, 0:2]),
                                  capped_error(pos[:, 1], true_states[:, 4:6])], axis=1))

        gif, durations = [], []
        for t in range(C + H):
            step_k = t - (C - 1)  # k <= 0: context (true frames), k >= 1: imagined
            act = ACTION_NAMES[int(w["tok_actions"][i, t])] if t < C - 1 + H else "-"
            phase = "CONTEXT (model reads true frames)" if step_k <= 0 else "IMAGINED (no simulator)"
            title = f"{name} | ep {ep} t0 {t0} | k = {step_k:+d} | {phase} | action: {act}"
            lines = [] if step_k <= 0 else [
                f"err agent {e[t, 0]:.1f} / ball {e[t, 1]:.1f} px" if e[t].max() < MAX_ERR_PX
                else f"err agent {e[t, 0]:.1f} / ball {'missing' if e[t, 1] >= MAX_ERR_PX else f'{e[t, 1]:.1f}'} px"
                for e in errs]
            panels = [(f[t], diff_panel(real[t], f[t])) for f in imag_frames]
            gif.append(compose(real[t], panels, labels, title, lines, args.upscale, font))
            durations.append(700 if step_k == 0 else 1500 if t == C + H - 1 else args.frame_ms)

        gif[0].save(args.out / f"{name}.gif", save_all=True, append_images=gif[1:], duration=durations, loop=0)
        strip(real, imag_frames, labels, args.strip_steps, C, args.upscale, font).save(args.out / f"{name}_strip.png")
        cells = " | ".join(f"{e[C - 1 + k, 1]:.2f}" for e in errs)
        index.append(f"| {name}.gif | {i} | {ep} | {t0} | {bool(contact[i])} | {cells} |")
        print(f"{name}: window {i} (ep {ep}, t0 {t0}, contact {bool(contact[i])}), "
              f"ball k={k}: " + ", ".join(f"{lab} {e[C - 1 + k, 1]:.2f}" for lab, e in zip(labels, errs)))

    (args.out / "index.md").write_text("\n".join(index) + "\n")
    print(f"wrote {len(picks)} GIFs + strips and index.md to {args.out}")


if __name__ == "__main__":
    main()
