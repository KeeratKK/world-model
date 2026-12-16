"""Step 5: train the token dynamics model (TokenGRU) with teacher forcing (stage 1 of the plan).

Usage:
    python scripts/train_token_model.py --config configs/token_gru.yaml
    python scripts/train_token_model.py --config configs/token_gru.yaml steps=2000 name=token_gru_quick
    python scripts/train_token_model.py --config configs/token_gru.yaml input_mode=learned name=token_gru_learned

Writes to runs/<name>/: config.yaml, metrics.csv (one row per evaluation), copy_baseline.json
(the copy-the-current-frame scores on the same val windows), model.pt (final weights incl. the
frozen codebook buffer, config, tokenizer hash, step) and model_best.pt (the same, at the eval with
the lowest val loss so far). metrics.csv also has tr_* columns: the same metrics on the first
`train_eval_episodes` train episodes.

Validation is teacher-forced, on fixed val windows of the training length (non-overlapping,
`window` transitions each, 6 per episode). Rollout evaluation comes later, as its own script.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from worldmodel.config import load_config, save_config
from worldmodel.data.tokens import check_aligned, load_codebook, load_split_tokens, load_token_manifest
from worldmodel.data.transitions import load_split_states, sample_windows
from worldmodel.eval.token_metrics import AccuracyCounter, object_cell_masks
from worldmodel.models.token_dynamics import TokenGRU
from worldmodel.training.csv_logger import CSVLogger
from worldmodel.training.device import pick_device, seed_everything
from worldmodel.training.token_losses import loss_fn, train_step


@dataclass
class TokenTrainConfig:
    name: str = "token_gru"  # run directory: <out_dir>/<name>
    data: str = "data/v1"  # raw episodes: actions and states (for object masks)
    tokens: str = "data/v1_tokens"  # exported token grids (D30)
    tokenizer: str = "runs/tokenizer_v1/model.pt"  # the frozen tokenizer: source of the codebook
    tokenizer_sha256: str = "172192c55925"  # tokens and codebook must come from this checkpoint
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # auto = cuda -> mps -> cpu
    input_mode: str = "codebook"  # "codebook" (frozen z_q) or "learned" (the ablation)
    hidden: int = 512
    num_layers: int = 1
    head: str = "full"  # "full" (separate weights per cell and code) or "factorized" (per-cell features + shared map)
    head_dim: int = 64  # features per cell for the factorized head
    head_act: str = "none"  # "none" or "relu" between the factorized head's two Linears
    window: int = 32  # transitions per training window (same as the state GRU)
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 20000  # optimizer steps (D17)
    eval_every: int = 1000
    eval_chunk: int = 50  # val windows per forward pass (memory: logits are 128 KB per frame)
    warmup: int = 4  # first positions of a window, before h has seen enough frames to know velocity
    train_eval_episodes: int = 100  # train episodes scored like val (tr_* columns), to see the overfitting gap


def parse_config() -> TokenTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=None, help="YAML file; omitted fields keep defaults")
    p.add_argument("overrides", nargs="*", help="key=value pairs that override the file")
    a = p.parse_args()
    return load_config(TokenTrainConfig, a.config, a.overrides)


def load_split(cfg: TokenTrainConfig, split: str, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """tokens (E, T+1, 8, 8) int64, actions (E, T) int64, object (E, T+1, 8, 8) bool, on `device`.

    object[e, t] marks the cells of frame t containing either body (object_cell_masks, computed
    from the true states once per split).
    """
    tokens = load_split_tokens(cfg.tokens, split, expected_sha256=cfg.tokenizer_sha256)
    states, actions = load_split_states(cfg.data, split)
    check_aligned(tokens, actions)
    states = torch.from_numpy(states).double()  # float64 so the masks match the renderer exactly
    # in blocks of episodes: on a 10x train split, one call would hold several GB of float64 intermediates
    obj = torch.cat([object_cell_masks(states[i : i + 1000]).any(dim=-3) for i in range(0, len(states), 1000)])
    return torch.from_numpy(tokens).to(device), torch.from_numpy(actions).to(device), obj.to(device)


def make_val_windows(tokens: torch.Tensor, actions: torch.Tensor, obj: torch.Tensor, window: int) -> dict:
    """Fixed, non-overlapping windows over whole episodes, for teacher-forced validation.

    Window k of episode e covers frames window*k ... window*k + window (window+1 frames, so
    consecutive windows share one frame) and actions window*k ... window*k + window - 1.
    Returns {"tokens": (W, window+1, 8, 8), "actions": (W, window), "object": (W, window, 8, 8)},
    where "object" is the mask of each window's TARGET frames 1..window.
    """

    E, T = actions.shape
    n = T // window

    starts = torch.arange(n, device=tokens.device) * window
    t_idx = starts[:, None] + torch.arange(window + 1, device=tokens.device)  # (n, window+1)

    tok = tokens[:, t_idx].reshape(E * n, window + 1, *tokens.shape[2:])
    act = actions[:, t_idx[:, :-1]].reshape(E * n, window)
    ob = obj[:, t_idx[:, 1:]].reshape(E * n, window, *obj.shape[2:])

    return {"tokens": tok, "actions": act, "object": ob}


def copy_baseline(val: dict) -> dict:
    """Scores of 'the next frame equals the current one' on the same windows validate() uses."""

    counter = AccuracyCounter()
    cur = val["tokens"][:, :-1]
    counter.update(cur, val["tokens"][:, 1:], cur, val["object"])
    return counter.summary()


def save_checkpoint(path: Path, model, cfg: TokenTrainConfig, tokenizer_sha256: str, step: int | None = None) -> None:
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "tokenizer_sha256": tokenizer_sha256,
                "step": step}, path)


@torch.no_grad()
def validate(model, val: dict, chunk: int, warmup: int) -> dict:
    """Teacher-forced score on the fixed val windows. Called every `eval_every` steps.

    val:    make_val_windows output, on the device:
            "tokens" (W, L+1, 8, 8), "actions" (W, L), "object" (W, L, 8, 8) (object cells of the
            target frames 1..L)
    chunk:  windows per forward pass. All W windows at once would need W*L*64*K logits (~2.5 GB
            for val), so loop over slices of `chunk` windows.
    warmup: positions t < warmup in each window are excluded from acc_changed_late.

    Returns a dict of plain floats:
        val_loss:          mean per-cell cross-entropy over ALL cells of all W windows. Chunks can
                           differ in size (the last one), so weight each chunk's mean by its size;
                           the result must not depend on `chunk`.
        acc_all, acc_object, acc_changed:
                           AccuracyCounter summary over all positions, predictions = argmax
        acc_changed_late:  changed-cell accuracy over positions t >= warmup only. The gap to
                           acc_changed shows how much the first frames (no velocity yet) cost.
    """

    model.eval()

    W, L = val["actions"].shape
    counter = AccuracyCounter()
    late = AccuracyCounter()

    total_loss = 0.0
    total_cells = 0

    for start in range(0, W, chunk):
        end = min(W, start + chunk)

        tokens = val["tokens"][start:end]
        actions = val["actions"][start:end]

        loss, logits = loss_fn(model, tokens, actions)

        total_loss += loss.item() * tokens[:, 1:].numel()
        total_cells += tokens[:, 1:].numel()

        preds = logits.argmax(dim=-1)
        counter.update(preds, tokens[:, 1:], tokens[:, :-1], val["object"][start:end])
        late.update(preds[:, warmup:], tokens[:, warmup + 1:], tokens[:, warmup:-1], val["object"][start:end, warmup:])

    val_loss = total_loss / total_cells
    return {
        "val_loss": val_loss,
        **counter.summary(),
        "acc_changed_late": late.summary()["acc_changed"]
    }


def main():
    cfg = parse_config()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    logger = CSVLogger(run_dir / "metrics.csv")

    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    tokenizer_sha256 = load_token_manifest(cfg.tokens)["tokenizer"]["sha256"]

    train_tokens, train_actions, train_obj = load_split(cfg, "train", device)
    val = make_val_windows(*load_split(cfg, "val", device), cfg.window)
    # The same windows and metrics on train episodes the model trains on: tr_* vs val shows overfitting
    # in accuracy terms (train far above val = memorizing; both equal = a capacity limit).
    n = cfg.train_eval_episodes
    train_eval = make_val_windows(train_tokens[:n], train_actions[:n], train_obj[:n], cfg.window)

    baseline = copy_baseline(val)
    (run_dir / "copy_baseline.json").write_text(json.dumps(baseline, indent=2))
    print(f"device {device} | train {tuple(train_tokens.shape)} | val windows {tuple(val['tokens'].shape)}")
    print("copy baseline: " + " | ".join(f"{k} {v:.3f}" for k, v in baseline.items()))

    model = TokenGRU(load_codebook(cfg.tokenizer), hidden=cfg.hidden, num_layers=cfg.num_layers,
                     input_mode=cfg.input_mode, head=cfg.head, head_dim=cfg.head_dim,
                     head_act=cfg.head_act).to(device)
    model.fit_input_stats(train_tokens, seed=cfg.seed)  # centering stats from TRAIN only, saved with the model
    print(f"input centering: global scale {model.input_scale.item():.3f}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.steps
    )

    generator = torch.Generator().manual_seed(cfg.seed)

    start_time = time.time()
    prev_loss_batch = []
    best_val = float("inf")
    for step in range(1, cfg.steps + 1):
        token_batch, action_batch = sample_windows(train_tokens, train_actions, cfg.window, cfg.batch_size, generator)

        loss = train_step(model, optimizer, token_batch, action_batch)
        lr_scheduler.step()

        prev_loss_batch.append(loss)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_metrics = validate(model, val, cfg.eval_chunk, cfg.warmup)
            tr = validate(model, train_eval, cfg.eval_chunk, cfg.warmup)
            train_metrics = {"tr_" + k.replace("val_", ""): v for k, v in tr.items()}  # tr_loss, tr_acc_*

            summary = {
                "step": step,
                "train_loss": float(np.mean(prev_loss_batch)),
                **val_metrics,
                **train_metrics,
                "lr": lr_scheduler.get_last_lr()[0],
                "time_s": time.time() - start_time
            }

            logger.log(summary)

            print(
                f"step {summary['step']:6d} | "
                f"train {summary['train_loss']:.4f} | "
                f"val {summary['val_loss']:.4f} | "
                f"all {summary['acc_all']:.3f} | "
                f"obj {summary['acc_object']:.3f} | "
                f"chg {summary['acc_changed']:.3f} (late {summary['acc_changed_late']:.3f}) | "
                f"tr chg {summary['tr_acc_changed']:.3f} | "
                f"lr {summary['lr']:.1e} | "
                f"{summary['time_s']:5.0f}s",
                flush=True,
            )

            prev_loss_batch = []

            # Best checkpoint by val loss (the objective). Saved as we go, so a run that overfits
            # still leaves its best model behind, whenever it stops.
            if summary["val_loss"] < best_val:
                best_val = summary["val_loss"]
                save_checkpoint(run_dir / "model_best.pt", model, cfg, tokenizer_sha256, step=step)

    save_checkpoint(run_dir / "model.pt", model, cfg, tokenizer_sha256, step=cfg.steps)


if __name__ == "__main__":
    main()
