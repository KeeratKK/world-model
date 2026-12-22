"""Step 6 diagnosis: does per-cell mode decoding also slow how errors compound over a rollout? (2026-12-22)

scripts/mode_decoding_k1.py showed that at k=1 the transformer's extra agent error is greedy raster
decoding: the per-cell mode of 64 samples matches the GRU. Here every rollout frame is decoded that way
(S samples at T=1 from the last 8 frames, the most common code per cell, fed back in), on a subset of the
val windows, against greedy and the GRU on the same windows (cached by scripts/drift_anatomy.py).

This also previews a parallel head (all 64 cells at once, trained with cross-entropy): per-cell modes of the
raster model's samples approximate the per-cell marginals such a head would learn.

Usage: python -u scripts/mode_rollouts.py [--samples 16] [--every 5]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.episodes import load_manifest
from worldmodel.data.tokens import load_split_tokens
from worldmodel.data.transitions import load_split_states
from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.drift import drift_components
from worldmodel.eval.horizon import horizon_summary
from worldmodel.eval.token_rollout import _decode_sequences, load_token_run, load_tokenizer, make_burn_in_windows
from worldmodel.models.token_generation import generate_frame
from worldmodel.training.device import pick_device, seed_everything

KS = [1, 5, 10, 25, 50]


@torch.no_grad()
def mode_imagine(model, context, actions, samples: int, generator, batch: int) -> torch.Tensor:
    """Like imagine_transformer, but each frame is the per-cell mode of `samples` T=1 samples."""
    C = context.shape[1]
    H = actions.shape[1] - C + 1
    frames, per = context, max(1, batch // samples)
    for h in range(H):
        now = C + h
        win = min(now, model.max_frames - 1)
        f, a = frames[:, now - win : now], actions[:, now - win : now]
        nxt = []
        for i in range(0, len(f), per):
            draws = generate_frame(model, f[i : i + per].repeat_interleave(samples, 0),
                                   a[i : i + per].repeat_interleave(samples, 0), temperature=1.0, generator=generator)
            # torch.mode has no MPS kernel; on the CPU, as in mode_decoding_k1.py (same tie-breaking)
            nxt.append(draws.reshape(-1, samples, 8, 8).cpu().mode(dim=1).values.to(draws.device))
        frames = torch.cat([frames, torch.cat(nxt)[:, None]], dim=1)
    return frames[:, C:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transformer", type=Path, default=Path("runs/token_transformer_corrupt_control_p2"))
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--batch", type=int, default=400, help="frames per generation call")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--cache", type=Path, default=Path("runs/drift_anatomy"))
    p.add_argument("--out", type=Path, default=Path("runs/mode_rollouts"))
    a = p.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    phys = PhysicsConfig(**load_manifest("data/v2")["physics_config"])
    st, ac = load_split_states("data/v2", "val")
    tok = load_split_tokens("data/v2_tokens", "val", expected_sha256="172192c55925")
    w = make_burn_in_windows(tok, st, ac, 8, 50, 10)
    rows = np.arange(0, len(w["true"]), a.every)
    true = w["true"][rows]
    tokenizer = load_tokenizer("runs/tokenizer_v1/model.pt", device)
    _, step, model = load_token_run(a.transformer / "model_best.pt", device)

    path = a.out / f"preds_mode_S{a.samples}_every{a.every}.npz"
    if path.exists():
        pred = np.load(path)["pred"]
    else:
        ctx = torch.from_numpy(w["context"][rows]).long().to(device)
        acts = torch.from_numpy(w["tok_actions"][rows]).long().to(device)
        g = torch.Generator(device=device).manual_seed(a.seed)
        t, out = time.time(), []
        for i in range(0, len(ctx), 50):
            out.append(mode_imagine(model, ctx[i : i + 50], acts[i : i + 50], a.samples, g, a.batch))
            print(f"  {i + 50}/{len(ctx)} windows ({time.time() - t:.0f}s)", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
        pred = _decode_sequences(tokenizer, torch.cat([ctx[:, -1:], torch.cat(out)], dim=1), 4096)
        np.savez_compressed(path, pred=pred, rows=rows, step=step, samples=a.samples)

    runs = {f"transformer per-cell mode (S={a.samples})": pred}
    for name, label in (("token_transformer_corrupt_control_p2", "transformer greedy"),
                        ("token_gru_tf24_control_s1", "GRU teacher-forced"), ("token_gru_corrupt_s1", "GRU corrupt")):
        z = np.load(a.cache / f"preds_{name}.npz")
        assert np.array_equal(z["true"][rows], true)
        runs[label] = z["pred"][rows]

    lines = [f"# Per-cell mode rollouts ({len(rows)} val windows, every {a.every}th; S={a.samples}; median px agent / ball)",
             "", "| rollout | " + " | ".join(f"k={k}" for k in KS) + " | ball missing k=50 | bias k=10 | abs along k=10 | across k=10 | abs along k=25 | across k=25 |",
             "|---" * (len(KS) + 6) + "|"]
    for label, pr in runs.items():
        s = horizon_summary(pr, true, phys, {"agent": 10.0, "ball": 8.0})
        c = drift_components(pr, true)
        f = lambda body, i, k, fn: fn(c[body]["total"][i][:, k])  # noqa: E731
        both = lambda i, k, fn, sign="": " / ".join(f"{f(b, i, k, fn):{sign}.2f}" for b in ("agent", "ball"))  # noqa: E731
        med = " | ".join(f"{s['agent']['all']['median'][k]:.2f} / {s['ball']['all']['median'][k]:.2f}" for k in KS)
        abs_med = lambda x: np.nanmedian(np.abs(x))  # noqa: E731
        lines.append(f"| {label} | {med} | {s['ball']['all']['missing'][50]:.3f} | {both(0, 10, np.nanmean, '+')} | "
                     f"{both(0, 10, abs_med)} | {both(1, 10, np.nanmedian)} | {both(0, 25, abs_med)} | {both(1, 25, np.nanmedian)} |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
