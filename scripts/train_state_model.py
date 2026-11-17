"""Step 3: train a dynamics model (MLP or GRU) on the true state.

Usage:
    python scripts/train_state_model.py --config configs/state_mlp.yaml
    python scripts/train_state_model.py --config configs/state_gru.yaml lr=3e-4 steps=5000 name=gru_quick

Writes to runs/<name>/: config.yaml (the resolved config), metrics.csv (one row per evaluation) and
model.pt (weights + normalizer + config; this is what scripts/eval_state_models.py loads).
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from worldmodel.config import load_config, save_config
from worldmodel.data.episodes import load_manifest
from worldmodel.data.normalize import Normalizer
from worldmodel.data.transitions import load_split_states, sample_windows
from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.horizon import horizon_curves, make_eval_windows
from worldmodel.models.state_dynamics import build_model, rollout
from worldmodel.training.device import pick_device, seed_everything
from worldmodel.training.state_losses import loss_fn, train_step


@dataclass
class StateTrainConfig:
    name: str = "state_mlp"  # run directory: <out_dir>/<name>
    model: str = "mlp"  # "mlp" or "gru"
    data: str = "data/v1"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # auto = cuda -> mps -> cpu
    hidden: int = 256
    num_layers: int = 3  # hidden layers for the MLP, stacked GRU layers for the GRU
    window: int = 1  # steps per training window: 1 = single transitions (MLP), ~32 for the GRU
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 20000  # optimizer steps (we sample windows, so there are no "epochs")
    eval_every: int = 1000
    eval_horizon: int = 50  # rollout length for the validation error
    eval_stride: int = 25  # steps between validation window starts


def parse_config() -> StateTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=None, help="YAML file; omitted fields keep defaults")
    p.add_argument("overrides", nargs="*", help="key=value pairs that override the file")
    a = p.parse_args()
    return load_config(StateTrainConfig, a.config, a.overrides)


class CSVLogger:
    """Appends one row per call to a CSV file. The first row's keys become the header."""

    def __init__(self, path: Path):
        self.path, self.fields = path, None

    def log(self, row: dict) -> None:
        new = self.fields is None
        if new:
            self.fields = list(row)
        with self.path.open("w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, self.fields)
            if new:
                w.writeheader()
            w.writerow(row)


def save_checkpoint(path: Path, model, norm: Normalizer, cfg: StateTrainConfig) -> None:
    """The normalizer goes in too: the model's weights are meaningless without the stats it was trained with."""
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "normalizer": norm.state_dict()}, path)


@torch.no_grad()
def validate(model, norm: Normalizer, val_states, val_actions, windows, phys_cfg: PhysicsConfig) -> dict:
    """Score the model on val. Called every `eval_every` steps.

    val_states (N, T+1, 8), val_actions (N, T): whole val episodes as tensors on the device.
    windows: (s0, actions, true) from make_eval_windows, with s0 and actions already tensors on
             the device and `true` left as a NumPy array (that's what horizon_curves takes).

    Returns a dict of three plain floats:
        val_loss:      the teacher-forced loss (loss_fn) on the whole val episodes
        val_agent_err: mean agent position error (px) at the LAST rollout step
        val_ball_err:  the same for the ball
    Comparing val_loss with the rollout errors over training shows whether a better one-step fit
    actually turns into better long rollouts.
    """

    model.eval()
    val_loss = loss_fn(model, norm, val_states, val_actions)

    s0, actions, ground_truth = windows

    pred_states = rollout(model, norm, s0, actions).cpu().numpy()
    curves = horizon_curves(pred_states, ground_truth, phys_cfg)

    val_agent_err = curves["agent"]["all"][-1]
    val_ball_err = curves["ball"]["all"][-1]

    return {
        "val_loss": val_loss.item(),
        "val_agent_err": val_agent_err,
        "val_ball_err": val_ball_err
    }


def main():
    cfg = parse_config()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    logger = CSVLogger(run_dir / "metrics.csv")
    phys_cfg = PhysicsConfig(**load_manifest(cfg.data)["physics_config"])

    # TODO 1. Seed everything (BEFORE building the model: its initial weights come from the global
    #         RNG) and pick the device.
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    # TODO 2. Load the train and val splits, and turn them into tensors on the device. The whole
    #         train split's states are ~6 MB, so they live on the GPU and sampling is pure indexing.
    #         Fit the Normalizer on TRAIN only.
    train_states, train_actions = load_split_states(cfg.data, "train")
    val_states_np, val_actions_np = load_split_states(cfg.data, "val")

    train_states, train_actions = torch.from_numpy(train_states).to(device), torch.from_numpy(train_actions).to(device)
    val_states, val_actions = torch.from_numpy(val_states_np).to(device), torch.from_numpy(val_actions_np).to(device)

    normalizer = Normalizer.fit(train_states)

    # TODO 3. Build the fixed validation windows with make_eval_windows (cfg.eval_horizon,
    #         cfg.eval_stride) and package them the way validate() expects.
    s0, acts, gt = make_eval_windows(val_states_np, val_actions_np, cfg.eval_horizon, cfg.eval_stride)
    s0, acts = torch.from_numpy(s0).to(device), torch.from_numpy(acts).to(device)
    validation_windows = (s0, acts, gt)
    # TODO 4. Build the model (build_model) and move it to the device. Optimizer: torch.optim.AdamW
    #         with cfg.lr and cfg.weight_decay. LR schedule:
    #         torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps), which decays the LR
    #         smoothly to 0 over training. Small regression problems like this one often get their
    #         last factor-of-2 in accuracy from the low-LR end of the schedule.
    #         Also a torch.Generator seeded with cfg.seed for sample_windows.
    model = build_model(cfg.model, cfg.hidden, cfg.num_layers)
    model = model.to(device)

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

    # TODO 5. The loop, for step in 1..cfg.steps:
    #         - sample a batch of windows (cfg.window, cfg.batch_size), train_step, scheduler.step()
    #         - keep the train losses since the last evaluation
    #         - every cfg.eval_every steps (and on the last step): build a row dict with step,
    #           the mean train loss since the last eval, the three validate() numbers, the current
    #           LR (scheduler.get_last_lr()[0]) and elapsed seconds; logger.log(row); print it.

    start_time = time.time()
    prev_loss_batch = []
    for step in range(1, cfg.steps + 1):
        state_batch, action_batch = sample_windows(
            train_states,
            train_actions,
            cfg.window,
            cfg.batch_size,
            generator
        )

        loss = train_step(model, optimizer, normalizer, state_batch, action_batch)
        lr_scheduler.step()

        prev_loss_batch.append(loss)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_metrics = validate(
                model, normalizer, val_states, val_actions, validation_windows, phys_cfg
            )
            summary = {
                "step": step,
                "train_loss": float(np.mean(prev_loss_batch)),
                **val_metrics,
                "lr": lr_scheduler.get_last_lr()[0],
                "time_s": time.time() - start_time
            }

            logger.log(summary)

            print(
                f"step {summary['step']:6d} | "
                f"train {summary['train_loss']:.4f} | "
                f"val {summary['val_loss']:.4f} | "
                f"agent {summary['val_agent_err']:6.2f}px | "
                f"ball {summary['val_ball_err']:6.2f}px | "
                f"lr {summary['lr']:.1e} | "
                f"{summary['time_s']:5.0f}s"
            )

            prev_loss_batch = []



    # TODO 6. save_checkpoint(run_dir / "model.pt", ...) at the end.
    save_checkpoint(run_dir / "model.pt", model, normalizer, cfg)


if __name__ == "__main__":
    main()
