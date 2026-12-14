"""Step 4: training objective for the tokenizer (autoencoder, then VQ-VAE at the bottom).

Reconstruction loss (D22): MSE on the [-1, 1] scale, against a raw (unsquashed) decoder output.
- MSE is the reconstruction term of the ELBO for a Gaussian decoder with fixed variance. It is a
  surrogate likelihood here: our pixels take exactly 3 colours. It was chosen because it is the
  standard choice, carries over to natural images (Atari), and matched a 3-class cross-entropy
  on object IoU in runs/loss_comparison/.
- Not L1: L1 is minimized by the per-pixel MEDIAN, and with objects at ~3% of pixels the median of
  an uncertain pixel is background, so objects get erased (seen in runs/loss_comparison/: the
  ball vanished for 1000+ steps). MSE is minimized by the MEAN, so uncertain objects blur instead.
- Not sigmoid + MSE: the gradient picks up a factor sigma'(logit), which is ~0 once the output
  saturates, and training stalls on a black image.
"""

from __future__ import annotations

import torch
from torch import nn
from worldmodel.models.autoencoder import preprocess


def reconstruction_loss(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the raw decoder output and the frames, on the [-1, 1] scale.

    out: (B, 3, H, W) raw decoder output, already on the [-1, 1] scale
    x:   (B, 3, H, W) frames in [0, 1], as `sample_frames` returns them
    returns: a scalar tensor, averaged over every element (with gradients)
    """

    x = preprocess(x)
    loss = nn.functional.mse_loss(out, x)

    return loss


def train_step(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor) -> float:
    """One gradient update on one batch of frames in [0, 1]. Returns the loss as a Python float."""

    model.train()
    optimizer.zero_grad()

    out = model(x)
    loss = reconstruction_loss(out, x)

    loss.backward()
    optimizer.step()

    return loss.item()


# --- VQ-VAE (paper eq. 3) ---

def vqvae_loss(
    out: torch.Tensor, x: torch.Tensor, vq_losses: dict[str, torch.Tensor], beta: float = 0.25
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total VQ-VAE loss = reconstruction + codebook + beta * commitment.

    out:       raw decoder output (B, 3, H, W), [-1, 1] scale
    x:         frames in [0, 1]
    vq_losses: the quantizer's unweighted {"codebook", "commitment"} terms
    beta:      commitment weight; 0.25 as in the paper (it reports results robust over 0.1-2.0)

    returns: (total, parts)
        total: scalar tensor with gradients, for .backward()
        parts: plain floats {"loss", "recon", "codebook", "commitment"} for logging, where
               "loss" is the total and "commitment" is the UNWEIGHTED term

    Why beta only on commitment: the codebook term trains the codes, the commitment term trains
    the encoder. The stop-gradients split them so the two sides can be weighted separately, and
    the paper keeps the codes moving at full speed while holding the encoder back more gently.
    """

    reconstruction = reconstruction_loss(out, x)
    total_loss = reconstruction + vq_losses["codebook"] + beta * vq_losses["commitment"]

    parts = {
        "loss": total_loss.item(),
        "recon": reconstruction.item(),
        "codebook": vq_losses["codebook"].item(),
        "commitment": vq_losses["commitment"].item()
    }

    return total_loss, parts


def vqvae_train_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, beta: float = 0.25
) -> dict[str, float]:
    """One gradient update of a VQVAE on frames in [0, 1]. Returns vqvae_loss's `parts` dict."""

    model.train()
    optimizer.zero_grad()

    out, _, vq_losses = model(x)
    total_loss, parts = vqvae_loss(out, x, vq_losses, beta)

    total_loss.backward()
    optimizer.step()

    return parts
