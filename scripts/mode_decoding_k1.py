"""Step 6 diagnosis: at k=1, is the transformer's extra agent error greedy raster decoding, or its belief?
(the user's design, 2026-12-21)

Teacher-forced argmax would leak the answer (the agent's true top cells give away where it is), so instead:
from the same true 8-frame context, sample N full next frames at T=1 and take each cell's most common code.
That is per-cell decoding, as the GRU does, but from the transformer's own beliefs. Compared on the same
windows with greedy (the transformer's rollout decoding) and with single samples.

    mode error ~ GRU (0.28 px agent): greedy raster decoding is the culprit
    mode error ~ greedy (0.34 px):    it is the model's belief

Shape check: per-cell modes can mix two positions into one frame (a split or smeared agent), which a
centroid would quietly average. For every decoding: agent pixel count and the largest distance of an agent
pixel from its centroid, against decoded TRUE frames as the reference (the agent is a radius-5 disc).

Usage: python -u scripts/mode_decoding_k1.py [--samples 64] [--every 1]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.tokens import load_split_tokens
from worldmodel.data.transitions import load_split_states
from worldmodel.eval.recon import OBJECTS, object_positions, palette_classes
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer, make_burn_in_windows
from worldmodel.models.autoencoder import to_image
from worldmodel.models.token_generation import generate_frame
from worldmodel.training.device import pick_device, seed_everything

BODY = {"agent": (0, slice(0, 2)), "ball": (1, slice(4, 6))}  # index in object_positions, state columns


@torch.no_grad()
def decode_stats(tokenizer, frames: torch.Tensor, chunk: int = 2000):
    """(N, 8, 8) tokens -> positions (N, 2, 2) and agent pixel count / max pixel distance from centroid (N,)."""
    pos, count, spread = [], [], []
    for i in range(0, len(frames), chunk):
        img = to_image(tokenizer.decode_indices(frames[i : i + chunk]))
        p = object_positions(img)
        mask = palette_classes(img) == OBJECTS["agent"]
        ys, xs = torch.meshgrid(torch.arange(64, device=img.device), torch.arange(64, device=img.device), indexing="ij")
        cx, cy = p[:, 0, 0] - 0.5, p[:, 0, 1] - 0.5
        d = torch.sqrt((xs[None] - cx[:, None, None]) ** 2 + (ys[None] - cy[:, None, None]) ** 2)
        pos.append(p.cpu())
        count.append(mask.sum((1, 2)).cpu())
        spread.append(torch.where(mask, d, torch.zeros_like(d)).amax((1, 2)).cpu())
    return torch.cat(pos).numpy(), torch.cat(count).numpy(), torch.cat(spread).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transformer", type=Path, default=Path("runs/token_transformer_corrupt_control_p2"))
    p.add_argument("--gru", type=Path, default=Path("runs/token_gru_tf24_control_s1"))
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--every", type=int, default=1, help="use every n-th val window")
    p.add_argument("--batch", type=int, default=200, help="frames per generation call")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/mode_decoding_k1"))
    a = p.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    st, ac = load_split_states("data/v2", "val")
    tok = load_split_tokens("data/v2_tokens", "val", expected_sha256="172192c55925")
    w = make_burn_in_windows(tok, st, ac, 8, 50, 10)
    ctx = torch.from_numpy(w["context"][:: a.every]).long().to(device)
    act = torch.from_numpy(w["tok_actions"][:: a.every, :8]).long().to(device)  # the 8th leads to frame k=1
    true_next = torch.from_numpy(w["future"][:: a.every, 0]).long().to(device)
    true_state = w["true"][:: a.every, 1]
    M, S = len(ctx), a.samples
    tokenizer = load_tokenizer("runs/tokenizer_v1/model.pt", device)
    _, step, tr = load_token_run(a.transformer / "model_best.pt", device)
    _, gstep, gru = load_token_run(a.gru / "model_best.pt", device)
    print(f"{M} windows, {S} samples each; transformer step {step}, GRU step {gstep}", flush=True)

    t = time.time()
    greedy = torch.cat([generate_frame(tr, ctx[i : i + a.batch], act[i : i + a.batch]) for i in range(0, M, a.batch)])
    gru_pred = gru(ctx, act)[0][:, -1].argmax(-1)
    per = max(1, a.batch // S)  # windows per call, each repeated S times
    g = torch.Generator(device=device).manual_seed(a.seed)
    samples = []
    for i in range(0, M, per):
        c = ctx[i : i + per].repeat_interleave(S, 0)
        x = act[i : i + per].repeat_interleave(S, 0)
        samples.append(generate_frame(tr, c, x, temperature=1.0, generator=g).reshape(-1, S, 8, 8).cpu())
        if i % (per * 100) == 0:
            print(f"  {i}/{M} windows sampled ({time.time() - t:.0f}s)", flush=True)
    samples = torch.cat(samples)  # (M, S, 8, 8)
    mode = samples.mode(dim=1).values.to(device)
    print(f"generation {time.time() - t:.0f}s", flush=True)
    agree = (samples == mode.cpu()[:, None]).float().mean(1)  # per cell: share of samples that agree with the mode
    np.savez_compressed(a.out / "frames.npz", greedy=greedy.cpu().numpy(), mode=mode.cpu().numpy(),
                        gru=gru_pred.cpu().numpy(), samples=samples[:, :8].numpy())

    rows = {"true tokens (floor)": true_next, "GRU argmax": gru_pred, "transformer greedy": greedy,
            "transformer per-cell mode": mode, "transformer one sample": samples[:, 0].to(device)}
    res = {name: decode_stats(tokenizer, f) for name, f in rows.items()}
    ref_count, ref_spread = res["true tokens (floor)"][1], res["true tokens (floor)"][2]
    lo, hi = np.percentile(ref_count, 1), np.percentile(ref_count, 99)
    spread_hi = np.percentile(ref_spread, 99)

    lines = [f"# k=1 decoding ({M} val windows, {S} samples at T=1; transformer step {step})", "",
             f"Agent shape reference (decoded true frames): pixel count 1-99% {lo:.0f}-{hi:.0f}, max spread 99% {spread_hi:.2f} px.",
             "'odd shape' = count outside that range or spread above it.", "",
             "| decoding | agent median / mean px | ball median / mean px | agent missing | ball missing | agent odd shape |",
             "|---|---|---|---|---|---|"]
    for name, (pos, count, spread) in res.items():
        cells = []
        for body, (i, cols) in BODY.items():
            e = np.linalg.norm(pos[:, i] - true_state[:, cols], axis=-1)
            cells.append(f"{np.nanmedian(e):.3f} / {np.nanmean(e):.3f}")
        miss = [f"{np.isnan(pos[:, i, 0]).mean():.4f}" for i in (0, 1)]
        odd = ((count < lo) | (count > hi) | (spread > spread_hi)).mean()
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {miss[0]} | {miss[1]} | {odd:.4f} |")
    changed = (true_next != ctx[:, -1]).cpu()
    lines += ["", f"Per-cell agreement of the samples with their mode: changed cells {agree[changed].mean():.3f}, "
              f"unchanged cells {agree[~changed].mean():.3f}.",
              f"Greedy equals the mode in {(greedy == mode).float().mean():.4f} of cells, "
              f"{(greedy == mode)[changed.to(device)].float().mean():.4f} of changed cells."]
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
