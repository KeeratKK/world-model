"""Step 4: plain convolutional autoencoder, the stepping stone to the VQ-VAE.

Interface, kept identical for the VQ-VAE so the encoder and decoder carry over unchanged:

    z   = model.encode(x)   x: (B, 3, 64, 64) frames in [0, 1]  ->  z: (B, latent_dim, 8, 8)
    out = model.decode(z)   z: (B, latent_dim, 8, 8)             ->  out: (B, 3, 64, 64), raw
    out = model(x)          same as decode(encode(x))

Scales (D22):
- Callers pass frames in [0, 1] (what `sample_frames` returns). The model rescales them to
  [-1, 1] with `preprocess` as the first thing `encode` does, as IRIS's tokenizer does.
- `decode` returns the RAW network output on the [-1, 1] scale: no sigmoid, no tanh, no clamp.
  A squashing output layer saturates on our dark background and training stalls (the sigmoid
  derivative goes to zero; see runs/loss_comparison/ and the step 4 notes). The loss compares
  `out` with `preprocess(x)` directly.
- `to_image(out)` maps back to [0, 1] and clamps, for display and metrics only. Never put it in
  the loss: the clamp has zero gradient wherever it is active.

Why an 8x8 grid of vectors rather than one flat vector per frame: the VQ-VAE quantizes each of
the 64 grid cells separately, giving 64 tokens per frame, and the transformer in step 6 predicts
those tokens. Each cell covers an 8x8-pixel patch, about the size of the ball, so the grid keeps
"where" information in its layout instead of making a dense layer learn it.

The VQ-VAE (later) is: z_e = encode(x) -> z_q = quantize(z_e) -> out = decode(z_q).
"""

from __future__ import annotations

import torch
from torch import nn


def preprocess(x: torch.Tensor) -> torch.Tensor:
    """Frames in [0, 1] -> the model's [-1, 1] scale."""
    x = x * 2.0 - 1.0
    return x


def to_image(out: torch.Tensor) -> torch.Tensor:
    """Raw decoder output ([-1, 1] scale, possibly a little outside it) -> image in [0, 1], clamped."""
    out = (out + 1.0) / 2.0
    out = out.clamp(0.0, 1.0)
    return out


class ConvAutoencoder(nn.Module):
    """Conv encoder (64x64 -> 8x8, three stride-2 stages) and a mirror-image decoder.

    Args:
        latent_dim: channels of the 8x8 latent grid (D). Becomes the codebook vector size later.
        base_channels: channels after the first downsampling stage. A common pattern doubles the
            channels each time the resolution halves (e.g. 32 -> 64 -> 128), so the compute per
            layer stays roughly constant.

    Design:
    - Encoder: three stride-2 convs, 64 -> 32 -> 16 -> 8, so each output cell sees an 8x8 patch.
      Strided convs learn their downsampling and keep "where" information that max pooling
      throws away. The encoder must end with `latent_dim` channels at 8x8.
    - Decoder: mirror image, three stages of nearest-neighbour upsample (x2) followed by a
      3x3 conv (padding 1), 8 -> 16 -> 32 -> 64, ending in 3 channels. Upsample + conv avoids
      the checkerboard artifacts that transposed convs produce when the kernel size isn't
      divisible by the stride (Odena et al. 2016); VQGAN and IRIS decoders do the same.
    - Activations: ReLU between layers.
    - No normalization layers. During training BatchNorm makes each frame's output depend on the
      rest of its batch, and in eval mode it switches to running statistics that can drift from
      what training saw. A network this small trains fine without it. (GroupNorm, as in VQGAN, is
      the fallback if training turns out unstable.)
    - No activation after the LAST encoder layer: a ReLU there would confine z to the
      non-negative orthant, and codebook vectors with negative coordinates would never be the
      nearest match, so they would start dead.
    - No activation after the LAST decoder layer: the output is raw on the [-1, 1] scale (D22).
      A ReLU couldn't produce the background (about -0.84), and a sigmoid/tanh saturates.

    Shape check while you write it: with stride 2, pick kernel size and padding so that each
    stage exactly halves the resolution (64 -> 32, not 31 or 33).
    """

    def __init__(self, latent_dim: int = 64, base_channels: int = 32):
        super().__init__()

        self.latent_dim = latent_dim

        # 64 -> 32 -> 16 -> 8
        # No final activation because we would be limiting the encoder to only use some small corner of the latent space
        self.encoder = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels * 2, latent_dim, kernel_size=4, stride=2, padding=1)
        )

        # No final ReLU so the output is raw on the [-1, 1] scale - allowing us to reach negative values
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(latent_dim, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = preprocess(x)
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)
