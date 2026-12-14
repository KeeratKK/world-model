"""Step 4: vector quantization, turning the autoencoder into a VQ-VAE (van den Oord et al. 2017).

    z_e = encode(x)               (B, D, 8, 8)  continuous, one D-vector per grid cell
    z_q, idx = quantize(z_e)      each cell's vector replaced by its NEAREST codebook vector;
                                  idx (B, 8, 8) holds which one: these are the frame's 64 tokens
    out = decode(z_q)             (B, 3, 64, 64), raw on the [-1, 1] scale, as before

Baseline design (agreed 2026-12-14, see DECISIONS):
- Codebook: K = 512 vectors of size D = latent_dim = 64, as an nn.Embedding. Default init.
- Codebook learned through its loss term (paper eq. 3), not EMA. EMA is the first fix if codes die.
- Losses, both returned UNWEIGHTED (beta is applied in tokenizer_losses.vqvae_loss):
      codebook   = || sg[z_e] - e ||^2   moves the chosen codes toward the encoder outputs
      commitment = || z_e - sg[e] ||^2   keeps the encoder close to its chosen codes
  sg = stop-gradient = .detach(). Both are MEANS over every element, like the MSE.
- Straight-through estimator: argmin has no gradient, so the decoder's gradient w.r.t. z_q is
  copied straight onto z_e. The forward VALUE must be exactly the codebook vector.

Expect lopsided usage: ~89% of cells are pure background (measured on the autoencoder), so a few
codes will cover most cells and the rest compete for the object cells.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.models.autoencoder import ConvAutoencoder


class VectorQuantizer(nn.Module):
    """Nearest-neighbour lookup into a learned codebook, per grid cell.

    Args:
        num_codes: K, the number of codebook vectors (the token vocabulary size).
        code_dim: D, the size of each vector. Must equal the encoder's latent_dim.

    Attributes:
        codebook: nn.Embedding(num_codes, code_dim). Row k is code k. (The tests read
            `codebook.weight` directly, so keep this name and type.)
    """

    def __init__(self, num_codes: int = 512, code_dim: int = 64):
        super().__init__()

        self.num_codes, self.code_dim = num_codes, code_dim

        self.codebook = nn.Embedding(num_codes, code_dim)

    def forward(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Quantize every cell of z_e to its nearest code.

        z_e: (B, D, H, W) encoder output
        returns:
            z_q:     (B, D, H, W). Value = the chosen codebook vectors; gradient flows to z_e
                     unchanged (straight-through).
            indices: (B, H, W) long, the chosen code per cell
            losses:  {"codebook": scalar, "commitment": scalar}, unweighted means
        """

        B, D, H, W = z_e.shape

        z_flat = z_e.permute(0, 2, 3, 1).reshape(-1, D)
        e = self.codebook.weight

        dists = -2 * (z_flat @ e.T) + (e ** 2).sum(dim=1)
        indices = dists.argmin(dim=1)

        z_q = self.codebook(indices)
        z_q = z_q.reshape(B, H, W, D).permute(0, 3, 1, 2)

        codebook_loss = nn.functional.mse_loss(z_q, z_e.detach())
        commitment_loss = nn.functional.mse_loss(z_e, z_q.detach())

        z_q_st = z_e + (z_q - z_e).detach()

        return z_q_st, indices.reshape(B, H, W), {"codebook": codebook_loss, "commitment": commitment_loss}

    def embed(self, indices: torch.Tensor) -> torch.Tensor:
        """Token indices (B, H, W) -> their codebook vectors as (B, D, H, W).

        Needed from step 6 on: the transformer predicts indices, and the decoder needs vectors.
        """
        embeddings = self.codebook(indices).permute(0, 3, 1, 2)
        return embeddings


class VQVAE(nn.Module):
    """Your ConvAutoencoder's encoder and decoder with a VectorQuantizer between them.

    Reuse ConvAutoencoder (build one inside and call its encode/decode) rather than copying
    its layers, so both models share one definition (D23).
    """

    def __init__(self, num_codes: int = 512, latent_dim: int = 64, base_channels: int = 32):
        super().__init__()

        self.num_codes, self.latent_dim = num_codes, latent_dim

        self.autoencoder = ConvAutoencoder(
            latent_dim=latent_dim,
            base_channels=base_channels
        )

        self.quantizer = VectorQuantizer(
            num_codes=num_codes,
            code_dim=latent_dim
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """x: (B, 3, 64, 64) frames in [0, 1] -> (out, indices, losses).

        out:     (B, 3, 64, 64) raw decoder output on the [-1, 1] scale (same as the autoencoder)
        indices: (B, 8, 8) the frame's tokens
        losses:  the quantizer's {"codebook", "commitment"}
        """

        z_e = self.autoencoder.encode(x)
        z_q, indices, losses = self.quantizer(z_e)
        out = self.autoencoder.decode(z_q)

        return out, indices, losses

    @torch.no_grad()
    def encode_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Frames in [0, 1] -> tokens (B, 8, 8). This is the frozen tokenizer's job in steps 5-6."""

        z_e = self.autoencoder.encode(x)
        _, indices, _ = self.quantizer(z_e)
        return indices

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Tokens (B, 8, 8) -> raw decoder output (B, 3, 64, 64). Turns imagined tokens into frames."""

        z_q = self.quantizer.embed(indices)
        return self.autoencoder.decode(z_q)
