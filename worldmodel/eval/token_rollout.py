"""Rollout evaluation plumbing for token models: windows with a burn-in, decoding imagined tokens
to object positions, and the frozen tokenizer / token-model loaders.

Shared by scripts/eval_token_models.py (the full horizon curves) and scripts/train_token_model.py
(a rollout check at every eval, for checkpoint selection in feedback training). The evaluation
logic itself lives in `imagine` (models/token_dynamics.py, the GRU), `imagine_transformer`
(models/token_generation.py), `imagine_parallel` (models/parallel_transformer.py), `object_positions` (eval/recon.py) and `horizon_summary` (eval/horizon.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from worldmodel.data.tokens import load_codebook
from worldmodel.eval.recon import object_positions
from worldmodel.models.autoencoder import to_image
from worldmodel.models.parallel_transformer import ParallelTokenTransformer, imagine_parallel
from worldmodel.models.token_dynamics import TokenGRU, imagine
from worldmodel.models.token_generation import imagine_transformer
from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.models.vq import VQVAE


def load_tokenizer(path: str | Path, device) -> VQVAE:
    """The frozen VQ-VAE from its checkpoint file (e.g. runs/tokenizer_v1/model.pt), in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    assert cfg.get("model") == "vqvae", f"{path} is not a VQ-VAE checkpoint"
    model = VQVAE(num_codes=cfg["num_codes"], latent_dim=cfg["latent_dim"], base_channels=cfg["base_channels"],
                  dead_after=cfg["dead_after"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def build_token_model(cfg: dict) -> TokenGRU | TokenTransformer | ParallelTokenTransformer:
    """The model a TokenTrainConfig (as a dict) describes. Configs from before step 6 have no "model"
    field: they are GRUs."""
    kind = cfg.get("model", "gru")
    if kind == "transformer":
        return TokenTransformer(load_codebook(cfg["tokenizer"]), d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                                n_heads=cfg["n_heads"], dropout=cfg["dropout"], max_frames=cfg["max_frames"],
                                input_mode=cfg["input_mode"], depth_labels=cfg.get("depth_labels", False))
    if kind == "parallel":
        return ParallelTokenTransformer(load_codebook(cfg["tokenizer"]), d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                                        n_heads=cfg["n_heads"], dropout=cfg["dropout"], max_frames=cfg["max_frames"],
                                        input_mode=cfg["input_mode"])
    if kind != "gru":
        raise ValueError(f"unknown model kind {kind!r}")
    return TokenGRU(load_codebook(cfg["tokenizer"]), hidden=cfg["hidden"], num_layers=cfg["num_layers"],
                    input_mode=cfg["input_mode"], head=cfg["head"], head_dim=cfg["head_dim"],
                    head_act=cfg["head_act"])


def imagine_any(model, context: torch.Tensor, actions: torch.Tensor, temperature: float = 0.0,
                generator: torch.Generator | None = None, **sampling) -> torch.Tensor:
    """`imagine` for any token model, same contract. Only the raster transformer can sample (temperature > 0).
    Extra keyword arguments (e.g. top_p) go to imagine_transformer."""
    if isinstance(model, TokenTransformer):
        return imagine_transformer(model, context, actions, temperature, generator, **sampling)
    if temperature != 0:
        raise ValueError("only the raster transformer can sample; this model's rollout is greedy")
    if isinstance(model, ParallelTokenTransformer):
        return imagine_parallel(model, context, actions)
    return imagine(model, context, actions)


def load_token_run(path: str | Path, device):
    """A token model checkpoint file -> (its saved config dict, the step it was saved at, model in eval mode)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_token_model(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return ckpt["config"], ckpt.get("step"), model.to(device).eval()


def make_burn_in_windows(tokens, states, actions, burn_in: int, horizon: int, stride: int) -> dict:
    """D18 windows whose start t0 >= burn_in - 1, ordered by start time, then episode.

    Returns a dict of NumPy arrays:
        context (M, C, 8, 8)    tokens of frames t0-C+1 .. t0
        tok_actions (M, C-1+H)  actions t0-C+1 .. t0+H-1 (the burn-in transitions, then the rollout)
        future (M, H, 8, 8)     true tokens of frames t0+1 .. t0+H (tokenizer floor only)
        s0 (M, 8), actions (M, H), true (M, H+1, 8)  as make_eval_windows
    plus "starts", the list of t0.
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


@torch.no_grad()
def positions_from_tokens(tokenizer, tokens: torch.Tensor, chunk: int = 4096) -> np.ndarray:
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


def _decode_sequences(tokenizer, frames: torch.Tensor, chunk: int) -> np.ndarray:
    M, H1 = frames.shape[:2]
    pos = positions_from_tokens(tokenizer, frames.reshape(M * H1, *frames.shape[2:]), chunk)
    return positions_to_states(pos.reshape(M, H1, 2, 2))


def token_rollout_states(model, tokenizer, w: dict, device, batch: int = 500, chunk: int = 4096,
                         temperature: float = 0.0, generator: torch.Generator | None = None,
                         **sampling) -> np.ndarray:
    """imagine on every window, then decode: (M, H+1, 8). k = 0 is the decoded last context frame.

    Puts the model in eval mode and restores its previous mode afterwards. temperature > 0 samples
    (transformer only); `generator` must be on `device`.
    """
    was_training = model.training
    model.eval()
    context = torch.from_numpy(w["context"]).long().to(device)
    acts = torch.from_numpy(w["tok_actions"]).long().to(device)
    preds = torch.cat([imagine_any(model, context[i : i + batch], acts[i : i + batch], temperature, generator, **sampling)
                       for i in range(0, len(context), batch)])  # (M, H, 8, 8)
    model.train(was_training)
    return _decode_sequences(tokenizer, torch.cat([context[:, -1:], preds], dim=1), chunk)


def floor_states(tokenizer, w: dict, device, chunk: int = 4096) -> np.ndarray:
    """The TRUE future tokens, decoded: what a perfect token model would still score."""
    frames = torch.from_numpy(np.concatenate([w["context"][:, -1:], w["future"]], axis=1)).long().to(device)
    return _decode_sequences(tokenizer, frames, chunk)


def ball_loss_rates(pred: np.ndarray) -> dict[str, float]:
    """How often a rollout loses the ball, and whether it comes back. pred: (M, H+1, 8), k = 0 the
    last context frame, NaN ball position = missing.

    vanish:  share of windows where the ball is missing at some step 1..H
    recover: of the windows that lose it before step H, the share where it is present again at any
             later step (NaN if no window loses it)
    """
    missing = np.isnan(pred[:, 1:, 4:6]).any(-1)
    seen_missing = np.cumsum(missing, axis=1) > 0
    lost = missing[:, :-1].any(1)
    back = (seen_missing[:, :-1] & ~missing[:, 1:]).any(1)
    return {"vanish": float(missing.any(1).mean()), "recover": float(back[lost].mean()) if lost.any() else float("nan")}


RECOVERY_BUCKETS = {"1_7": (1, 7), "8_12": (8, 12), "13_40": (13, 40)}  # step of the first loss, inclusive


def ball_recovery_buckets(pred: np.ndarray, within: int = 10) -> dict[str, int]:
    """Recovery by when the ball is FIRST lost (D50): counts lost_<bucket> and back_<bucket>, where back =
    present again at any of the next `within` steps. The buckets are the situations of a 8-frame context:
    1-7 still holds true frames, 8-12 only generated ones but with different depth labels, 13+ all at the
    label cap. Losses after step 40 are left out: they don't have 10 steps left. pred as ball_loss_rates.
    """
    missing = np.isnan(pred[..., 4:6]).any(-1)
    missing[:, 0] = False
    first = np.where(missing.any(1), missing.argmax(1), 0)
    out = {}
    for name, (lo, hi) in RECOVERY_BUCKETS.items():
        rows = np.flatnonzero((first >= lo) & (first <= hi))
        back = sum(bool((~missing[i, first[i] + 1 : first[i] + 1 + within]).any()) for i in rows)
        out[f"lost_{name}"], out[f"back_{name}"] = len(rows), back
    return out
