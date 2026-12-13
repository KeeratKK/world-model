"""Step 4: training objective for the tokenizer (autoencoder now; VQ terms are added later).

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
