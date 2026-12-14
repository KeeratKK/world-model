"""Step 4: look past the mean metrics of a trained tokenizer (autoencoder or VQ-VAE).

Usage:
    python scripts/inspect_recon.py runs/autoencoder
    python scripts/inspect_recon.py runs/autoencoder --split val --worst 12

Scores EVERY frame of a split (not the training-time val subset) and writes to <run>/inspect/:
    pixel_errors.json   how large the per-pixel errors are, split by background / object
                        interior / object edge, in 0-255 grey levels
    worst_ball.png      the K frames with the lowest ball IoU: real (top), reconstruction
                        (middle), |error| amplified 8x (bottom)
    worst_ball.json     those frames with their episode, time step and true state, plus mean
                        ball IoU grouped by situation (touching the agent / near a wall / free)
    codes.json          VQ-VAE only: code usage over the whole split, and how the cells split
                        between background-only and object codes
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from worldmodel.data.frames import frames_to_float, load_split_frames
from worldmodel.data.transitions import load_split_states
from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.codebook import code_usage
from worldmodel.eval.recon import OBJECTS, palette_classes
from worldmodel.models.autoencoder import to_image
from worldmodel.training.device import pick_device

ERR_GAIN = 8  # error-row amplification, so small errors are visible


# scripts/ is not a package: load the training script by path to reuse its config and builder.
_spec = importlib.util.spec_from_file_location("train_autoencoder", Path(__file__).parent / "train_autoencoder.py")
train_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_script)


def load_model(run_dir: Path, device):
    ckpt = torch.load(run_dir / "model.pt", map_location=device)
    cfg = train_script.AutoencoderTrainConfig(**ckpt["config"])  # old checkpoints lack `model`: defaults to "ae"
    model = train_script.build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def edge_mask(cls: torch.Tensor) -> torch.Tensor:
    """(B, H, W) True where a pixel's 4-neighbourhood contains a different class."""
    edge = torch.zeros_like(cls, dtype=torch.bool)
    edge[:, 1:] |= cls[:, 1:] != cls[:, :-1]
    edge[:, :-1] |= cls[:, :-1] != cls[:, 1:]
    edge[:, :, 1:] |= cls[:, :, 1:] != cls[:, :, :-1]
    edge[:, :, :-1] |= cls[:, :, :-1] != cls[:, :, 1:]
    return edge


@torch.no_grad()
def score(model, frames_u8: torch.Tensor, chunk: int = 500):
    """Per-frame IoU per object, plus per-pixel |error| histograms by pixel region."""
    ious = {name: [] for name in OBJECTS}
    regions = ["background", "object_interior", "object_edge"]
    hist = {r: torch.zeros(256, dtype=torch.long) for r in regions}
    class_flips = 0
    all_idx, obj_cell = [], []
    for i in range(0, len(frames_u8), chunk):
        x = frames_to_float(frames_u8[i : i + chunk])
        out = model(x)
        if isinstance(out, tuple):
            out, idx, _ = out
            all_idx.append(idx.cpu())
        recon = to_image(out)
        ct, cp = palette_classes(x), palette_classes(recon)
        class_flips += (ct != cp).sum().item()
        if all_idx:  # does each 8x8 cell contain any object pixel?
            B, H, W = ct.shape
            obj_cell.append((ct > 0).view(B, H // 8, 8, W // 8, 8).any(4).any(2).cpu())
        for name, k in OBJECTS.items():
            p, t = cp == k, ct == k
            inter, union = (p & t).sum((1, 2)).float(), (p | t).sum((1, 2)).float()
            iou = torch.where(t.sum((1, 2)) > 0, inter / union.clamp(min=1), torch.nan)
            ious[name].append(iou.cpu())
        # max-over-channels error per pixel, in grey levels
        err = ((recon - x).abs().amax(1) * 255).round().long().clamp(max=255)
        edge = edge_mask(ct)
        masks = {"background": (ct == 0) & ~edge, "object_interior": (ct > 0) & ~edge, "object_edge": edge}
        for r, m in masks.items():
            hist[r] += torch.bincount(err[m].cpu(), minlength=256)
    codes = (torch.cat(all_idx), torch.cat(obj_cell)) if all_idx else None
    return {k: torch.cat(v).numpy() for k, v in ious.items()}, hist, class_flips, codes


def summarize_codes(idx: torch.Tensor, obj: torch.Tensor, num_codes: int) -> dict:
    """Usage overall, and separately for background-only cells and cells with an object."""
    counts = torch.bincount(idx.flatten(), minlength=num_codes)
    top = counts.argsort(descending=True)[:10]
    return {
        "all_cells": code_usage(idx, num_codes),
        "background_cells": code_usage(idx[~obj], num_codes),
        "object_cells": code_usage(idx[obj], num_codes),
        "share_of_cells_with_object": float(obj.float().mean()),
        "top10_codes": [{"code": int(c), "share": float(counts[c] / counts.sum())} for c in top],
    }


def summarize_hist(h: torch.Tensor) -> dict:
    n = h.sum().item()
    cdf = torch.cumsum(h, 0).double() / n
    levels = torch.arange(256).double()
    return {
        "pixels": n,
        "mean_err": float((h.double() * levels).sum() / n),
        "median_err": int((cdf >= 0.5).nonzero()[0]),
        "p99_err": int((cdf >= 0.99).nonzero()[0]),
        "max_err": int(h.nonzero().max()),
        "share_over_10": float(1 - cdf[10]),
        "share_over_32": float(1 - cdf[32]),
    }


def situation(state: np.ndarray, phys: PhysicsConfig) -> dict:
    agent, ball = state[0:2], state[4:6]
    gap = float(np.linalg.norm(agent - ball) - phys.agent_radius - phys.ball_radius)
    wall = float(min(ball.min(), (phys.arena_size - ball).min()) - phys.ball_radius)
    return {"agent_ball_gap_px": round(gap, 2), "ball_wall_gap_px": round(wall, 2),
            "ball_speed": round(float(np.linalg.norm(state[6:8])), 2)}


def save_worst_grid(path: Path, model, frames: torch.Tensor, scale: int = 4) -> None:
    with torch.no_grad():
        recon = to_image(train_script.reconstruct(model, frames))
    err = ((recon - frames).abs() * ERR_GAIN).clamp(0, 1)
    rows = [frames, recon, err]
    n, _, h, w = frames.shape
    gap = 2
    canvas = torch.ones(3, len(rows) * (h * scale + gap) - gap, n * (w * scale + gap) - gap)
    for r, imgs in enumerate(rows):
        big = imgs.cpu().repeat_interleave(scale, 2).repeat_interleave(scale, 3)
        for i in range(n):
            y, x = r * (h * scale + gap), i * (w * scale + gap)
            canvas[:, y : y + h * scale, x : x + w * scale] = big[i]
    Image.fromarray((canvas.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--data", default="data/v1")
    p.add_argument("--split", default="val")
    p.add_argument("--worst", type=int, default=10)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = pick_device(a.device)
    model = load_model(a.run_dir, device)
    out = a.run_dir / "inspect"
    out.mkdir(exist_ok=True)

    frames = torch.from_numpy(load_split_frames(a.data, a.split)).to(device)
    states, _ = load_split_states(a.data, a.split)  # (E, T+1, 8), same episode order as frames
    E, T1, _ = states.shape
    assert E * T1 == len(frames), "frames and states are not aligned"
    flat_states = states.reshape(-1, 8)
    phys = PhysicsConfig()

    ious, hist, flips, codes = score(model, frames)
    if codes is not None:
        code_stats = summarize_codes(*codes, model.num_codes)
        (out / "codes.json").write_text(json.dumps(code_stats, indent=2))
        print(json.dumps(code_stats, indent=2))

    pix = {r: summarize_hist(h) for r, h in hist.items()}
    pix["palette_class_flips"] = flips
    pix["total_pixels"] = int(frames.shape[0] * frames.shape[2] * frames.shape[3])
    (out / "pixel_errors.json").write_text(json.dumps(pix, indent=2))

    ball = ious["ball"]
    order = np.argsort(np.where(np.isnan(ball), np.inf, ball))[: a.worst]
    worst = []
    for idx in order:
        ep, t = divmod(int(idx), T1)
        worst.append({"frame": int(idx), "episode": ep, "t": t, "ball_iou": round(float(ball[idx]), 4),
                      "agent_iou": round(float(ious["agent"][idx]), 4), **situation(flat_states[idx], phys)})

    sit = [situation(s, phys) for s in flat_states]
    touching = np.array([s["agent_ball_gap_px"] < 1.0 for s in sit])
    walled = np.array([s["ball_wall_gap_px"] < 1.0 for s in sit]) & ~touching
    free = ~touching & ~walled
    groups = {name: {"frames": int(m.sum()), "mean_ball_iou": float(np.nanmean(ball[m])),
                     "min_ball_iou": float(np.nanmin(ball[m]))}
              for name, m in [("touching_agent", touching), ("at_wall", walled), ("free", free)]}
    (out / "worst_ball.json").write_text(json.dumps({"by_situation": groups, "worst": worst}, indent=2))

    save_worst_grid(out / "worst_ball.png", model, frames_to_float(frames[torch.from_numpy(order).to(device)]))

    print(json.dumps(pix, indent=2))
    print(json.dumps(groups, indent=2))
    for w in worst:
        print(w)


if __name__ == "__main__":
    main()
