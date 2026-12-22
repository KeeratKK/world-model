"""Step 6 diagnosis: does the transformer's extra spread come from its 8-frame window? (2026-12-21)

The GRU carries a hidden state from the 8 true burn-in frames through the whole rollout; the transformer
only ever sees its last <= 8 frames, so from rollout step 9 on its view of the motion comes entirely from
frames it generated itself. Two tests, same D36 windows (val, burn-in 8, horizon 50):

    A. GRU without memory: at every step reset h and run the GRU over only the last W frames (true or
       generated) with their actions, then predict the next frame. W = 8 sees exactly what the transformer
       sees. "full" is the normal rollout (`imagine`).
    B. transformer with a shorter window: generate each frame from the last W < 8 frames.

Usage:
    python -u scripts/context_window_rollouts.py            # rollouts cached in --out, then the tables
Rollouts are greedy and deterministic; preds_<label>.npz are reused when present.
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
from worldmodel.eval.token_rollout import (_decode_sequences, load_token_run, load_tokenizer, make_burn_in_windows,
                                           token_rollout_states)
from worldmodel.models.token_generation import generate_frame
from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.training.device import pick_device, seed_everything

KS = [1, 5, 10, 25, 50]


@torch.no_grad()
def windowed_imagine(model, context: torch.Tensor, actions: torch.Tensor, window: int) -> torch.Tensor:
    """Greedy rollout where every frame is predicted from only the last `window` frames (true or generated)
    and the actions taken in them. Same contract as imagine / imagine_transformer."""
    C = context.shape[1]
    H = actions.shape[1] - C + 1
    frames = context
    for h in range(H):
        now = C + h
        lo = max(0, now - window)
        f, a = frames[:, lo:now], actions[:, lo:now]
        if isinstance(model, TokenTransformer):
            nxt = generate_frame(model, f, a)
        else:
            logits, _ = model(f, a)  # h = None: a fresh hidden state every step
            nxt = logits[:, -1].argmax(-1)
        frames = torch.cat([frames, nxt[:, None]], dim=1)
    return frames[:, C:]


def rollout(model, tokenizer, w, device, window, batch):
    """(M, H+1, 8) decoded states, as token_rollout_states. window None = the model's normal rollout."""
    if window is None:
        return token_rollout_states(model, tokenizer, w, device, batch=batch)
    context = torch.from_numpy(w["context"]).long().to(device)
    acts = torch.from_numpy(w["tok_actions"]).long().to(device)
    preds = torch.cat([windowed_imagine(model, context[i : i + batch], acts[i : i + batch], window)
                       for i in range(0, len(context), batch)])
    if device.type == "mps":
        torch.mps.empty_cache()
    return _decode_sequences(tokenizer, torch.cat([context[:, -1:], preds], dim=1), 4096)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transformer", type=Path, default=Path("runs/token_transformer_corrupt_control_p2"))
    p.add_argument("--grus", type=Path, nargs="+", default=[Path("runs/token_gru_tf24_control_s1"), Path("runs/token_gru_corrupt_s1")])
    p.add_argument("--transformer-windows", type=int, nargs="+", default=[8, 6, 4])
    p.add_argument("--gru-windows", default="full,8,4")
    p.add_argument("--data", default="data/v2")
    p.add_argument("--tokens", default="data/v2_tokens")
    p.add_argument("--tokenizer", default="runs/tokenizer_v1/model.pt")
    p.add_argument("--tokenizer-sha256", default="172192c55925")
    p.add_argument("--split", default="val")
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/context_window"))
    a = p.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    phys = PhysicsConfig(**load_manifest(a.data)["physics_config"])
    states, actions = load_split_states(a.data, a.split)
    tokens = load_split_tokens(a.tokens, a.split, expected_sha256=a.tokenizer_sha256)
    w = make_burn_in_windows(tokens, states, actions, 8, 50, 10)
    tokenizer = load_tokenizer(a.tokenizer, device)

    jobs = [(a.transformer, wdw) for wdw in a.transformer_windows]
    jobs += [(g, None if s == "full" else int(s)) for g in a.grus for s in a.gru_windows.split(",")]
    preds = {}
    for run, window in jobs:
        _, step, model = load_token_run(run / "model_best.pt", device)
        label = f"{run.name} W={window or 'full'}"
        path = a.out / f"preds_{run.name}_W{window or 'full'}.npz"
        if path.exists():
            preds[label] = np.load(path)["pred"]
            print(f"{label}: cached", flush=True)
            continue
        t = time.time()
        preds[label] = rollout(model, tokenizer, w, device, window, a.batch)
        np.savez_compressed(path, pred=preds[label], true=w["true"], step=step, window=-1 if window is None else window)
        print(f"{label} (step {step}): {time.time() - t:.0f}s", flush=True)

    lines = [f"# Context window ({a.split}, {len(w['true'])} windows; median px, agent / ball)", "",
             "| rollout | " + " | ".join(f"k={k}" for k in KS) + " | bias k=10 | abs along k=10 | across k=10 | bias k=25 | abs along k=25 | across k=25 |",
             "|---" * (len(KS) + 7) + "|"]
    for label, pred in preds.items():
        s = horizon_summary(pred, w["true"], phys, {"agent": 10.0, "ball": 8.0})
        comp = drift_components(pred, w["true"])
        med = " | ".join(f"{s['agent']['all']['median'][k]:.2f} / {s['ball']['all']['median'][k]:.2f}" for k in KS)
        extra = []
        for k in (10, 25):
            for name, f in (("bias", lambda c: np.nanmean(c["total"][0][:, k])),
                            ("along", lambda c: np.nanmedian(np.abs(c["total"][0][:, k]))),
                            ("across", lambda c: np.nanmedian(c["total"][1][:, k]))):
                extra.append(f"{f(comp['agent']):+.2f} / {f(comp['ball']):+.2f}" if name == "bias"
                             else f"{f(comp['agent']):.2f} / {f(comp['ball']):.2f}")
        lines.append(f"| {label} | {med} | " + " | ".join(extra) + " |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
