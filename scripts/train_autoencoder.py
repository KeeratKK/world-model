"""Step 4: train the tokenizer on frames: the plain conv autoencoder or the VQ-VAE.

Usage:
    python scripts/train_autoencoder.py --config configs/autoencoder.yaml
    python scripts/train_autoencoder.py --config configs/vqvae.yaml
    python scripts/train_autoencoder.py --config configs/autoencoder.yaml steps=2000 name=ae_quick

Writes to runs/<name>/:
    config.yaml          the resolved config
    metrics.csv          one row per evaluation (for the VQ-VAE also code usage on val)
    recon_<step>.png     real val frames (top row) above their reconstructions (bottom row),
                         saved at every evaluation: watch the objects appear after the
                         background plateau
    model.pt             weights + config
"""

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from worldmodel.config import load_config, save_config
from worldmodel.data.frames import frames_to_float, load_split_frames, sample_frames
from worldmodel.eval.recon import object_metrics
from worldmodel.models.autoencoder import ConvAutoencoder, to_image
from worldmodel.models.vq import VQVAE
from worldmodel.training.csv_logger import CSVLogger
from worldmodel.training.device import pick_device, seed_everything
from worldmodel.training.tokenizer_losses import reconstruction_loss, train_step, vqvae_train_step
from worldmodel.eval.codebook import code_usage

VAL_SUBSET_SEED = 0  # fixed, NOT cfg.seed: every run is scored on the same val frames


@dataclass
class AutoencoderTrainConfig:
    name: str = "autoencoder"  # run directory: <out_dir>/<name>
    model: str = "ae"  # "ae" (plain conv autoencoder) or "vqvae"
    data: str = "data/v1"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # auto = cuda -> mps -> cpu
    latent_dim: int = 64
    base_channels: int = 32
    num_codes: int = 512  # vqvae only: codebook size K
    beta: float = 0.25  # vqvae only: commitment weight
    dead_after: int = 0  # vqvae only: restart a code unused for this many steps (0 = off)
    restart_until: float = 0.85  # vqvae only: no restarts after this fraction of the steps
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    steps: int = 20000  # optimizer steps on randomly sampled frames
    eval_every: int = 1000
    val_frames: int = 4000  # size of the fixed val subset scored at every evaluation
    grid_frames: int = 8  # frames shown in each recon_<step>.png


def parse_config() -> AutoencoderTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=None, help="YAML file; omitted fields keep defaults")
    p.add_argument("overrides", nargs="*", help="key=value pairs that override the file")
    a = p.parse_args()
    return load_config(AutoencoderTrainConfig, a.config, a.overrides)


def load_val_subset(data: str, n: int, device: torch.device) -> torch.Tensor:
    """A fixed random subset of n val frames, float (n, 3, 64, 64) in [0, 1] on the device.

    Drawn with VAL_SUBSET_SEED, so runs with different training seeds are compared on the same
    frames. 4000 frames as float32 is ~200 MB.
    """
    
    val = load_split_frames(data, "val")
    idx = np.random.default_rng(VAL_SUBSET_SEED).choice(len(val), size=min(n, len(val)), replace=False)
    return frames_to_float(torch.from_numpy(val[np.sort(idx)]).to(device))


def build_model(cfg: AutoencoderTrainConfig) -> torch.nn.Module:
    """The model named by cfg.model, with the config's sizes. Also used to reload checkpoints."""
    if cfg.model == "ae":
        return ConvAutoencoder(latent_dim=cfg.latent_dim, base_channels=cfg.base_channels)
    if cfg.model == "vqvae":
        return VQVAE(num_codes=cfg.num_codes, latent_dim=cfg.latent_dim, base_channels=cfg.base_channels,
                     dead_after=cfg.dead_after)
    raise ValueError(f"unknown model {cfg.model!r}: expected 'ae' or 'vqvae'")


def reconstruct(model, x: torch.Tensor) -> torch.Tensor:
    """Raw decoder output for either model: the VQ-VAE returns (out, indices, losses)."""
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def grid_indices(n_val: int, n: int) -> torch.Tensor:
    """n frames spread evenly over the val subset, the same ones at every evaluation."""
    return torch.linspace(0, n_val - 1, n).long()


@torch.no_grad()
def save_recon_grid(path: Path, model, frames: torch.Tensor, scale: int = 4) -> None:
    """Save real frames (top row) above their reconstructions (bottom row) as a PNG.

    frames: (n, 3, 64, 64) in [0, 1]. Upscaled with nearest neighbour so single pixels stay
    visible, with a 2-px white gap between tiles.
    """

    was_training = model.training
    model.eval()
    recon = to_image(reconstruct(model, frames))
    model.train(was_training)

    n, _, h, w = frames.shape
    gap = 2
    canvas = torch.ones(3, 2 * h * scale + gap, n * (w * scale + gap) - gap)

    for row, imgs in enumerate([frames, recon]):

        big = imgs.detach().cpu().repeat_interleave(scale, 2).repeat_interleave(scale, 3)

        for i in range(n):

            y, x = row * (h * scale + gap), i * (w * scale + gap)
            canvas[:, y : y + h * scale, x : x + w * scale] = big[i]

    arr = (canvas.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def save_checkpoint(path: Path, model, cfg: AutoencoderTrainConfig) -> None:
    """The config goes in too: build_model needs it to rebuild the model."""
    torch.save({"config": asdict(cfg), "model": model.state_dict()}, path)


@torch.no_grad()
def validate(model, val_x: torch.Tensor, batch_size: int = 500) -> dict:
    """Score the model on the fixed val subset. Called every `eval_every` steps.

    val_x: (N, 3, 64, 64) float frames in [0, 1], already on the device.

    Returns a dict of plain floats:
        val_loss:  reconstruction_loss over all N frames (the same quantity training minimizes)
        plus every key of object_metrics(to_image(reconstructions), val_x), i.e.
        agent_iou, agent_pos_err_px, agent_missing, ball_iou, ball_pos_err_px, ball_missing

    VQ-VAE (the model returns a tuple (out, indices, losses) instead of a tensor), ALSO:
        val_codebook, val_commitment:  the quantizer's two (unweighted) loss terms, as means
                                       over all N frames
        codes_used, usage_fraction, perplexity:  code_usage(...) of the indices of ALL N frames,
                                       with num_codes = model.num_codes
    val_loss stays the reconstruction MSE alone, so it is comparable with the autoencoder's.
    """

    model.eval()

    N = len(val_x)

    total_loss = 0.0
    total_codebook = 0.0
    total_commitment = 0.0

    reconstructions = []
    all_indices = []

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)

        x = val_x[start:end]
        output = model(x)

        if isinstance(output, tuple):  # VQ-VAE
            out, indices, losses = output
            total_codebook += losses["codebook"] * len(x)
            total_commitment += losses["commitment"] * len(x)
            all_indices.append(indices)
        else:  # plain autoencoder
            out = output

        total_loss += reconstruction_loss(out, x) * len(x)
        reconstructions.append(out)

    val_loss = total_loss / N

    recons = torch.cat(reconstructions, dim=0)
    recons = to_image(recons)
    metrics = object_metrics(recons, val_x)

    results = {"val_loss": val_loss.item(), **metrics}

    # For VQ-VAE metrics only
    if all_indices:
        indices = torch.cat(all_indices, dim=0)
        results.update({
            "val_codebook": (total_codebook / N).item(),
            "val_commitment": (total_commitment / N).item(),
            **code_usage(indices, model.num_codes),
        })

    return results


def main():
    cfg = parse_config()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    logger = CSVLogger(run_dir / "metrics.csv")

    seed_everything(cfg.seed)
    device = pick_device(cfg.device)

    train_frames = load_split_frames(cfg.data, "train")
    train_frames = torch.from_numpy(train_frames).to(device)

    val_frames = load_val_subset(cfg.data, cfg.val_frames, device)
    grid_frames = val_frames[grid_indices(len(val_frames), cfg.grid_frames)]

    model = build_model(cfg).to(device)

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
    restarts = 0  # dead-code restarts since the last eval
    restart_stop = int(cfg.restart_until * cfg.steps)
    for step in range(1, cfg.steps + 1):
        frame_batch = sample_frames(train_frames, cfg.batch_size, generator)

        if cfg.model == "vqvae":
            # Stop restarting near the end, so every final code is one the decoder has learned.
            model.quantizer.allow_restarts = step <= restart_stop
            parts = vqvae_train_step(model, optimizer, frame_batch, cfg.beta)
            restarts += model.quantizer.last_restarts
        else:
            parts = {"loss": train_step(model, optimizer, frame_batch)}
        lr_scheduler.step()

        prev_loss_batch.append(parts)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_metrics = validate(model, val_frames)

            summary = {
                "step": step,
                # train_loss is the TOTAL loss
                # for the VQ-VAE, compare train_recon with val_loss
                **{f"train_{k}": float(np.mean([p[k] for p in prev_loss_batch])) for k in prev_loss_batch[0]},
                **val_metrics,
                **({"restarts": restarts} if cfg.model == "vqvae" else {}),
                "lr": lr_scheduler.get_last_lr()[0],
                "time_s": time.time() - start_time
            }

            logger.log(summary)
            save_recon_grid(run_dir / f"recon_{step:06d}.png", model, grid_frames)

            print(
                f"step {step:6d} | "
                f"train {summary['train_loss']:.5f} | val {summary['val_loss']:.5f} | "
                f"agent IoU {summary['agent_iou']:.3f} ({summary['agent_pos_err_px']:.2f}px) | "
                f"ball IoU {summary['ball_iou']:.3f} ({summary['ball_pos_err_px']:.2f}px) | "
                + (f"codes {summary['codes_used']} (ppl {summary['perplexity']:.1f}) | " if "codes_used" in summary else "")
                + (f"restarts {summary['restarts']} | " if "restarts" in summary else "")
                + f"{summary['time_s']:4.0f}s"
            )

            prev_loss_batch = []
            restarts = 0

    save_checkpoint(run_dir / "model.pt", model, cfg)


if __name__ == "__main__":
    main()
