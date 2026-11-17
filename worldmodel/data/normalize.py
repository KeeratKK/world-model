"""Per-dimension normalization of states and state deltas (step 3; reused for latents later).

Why normalize: the 8 state numbers live on very different scales (positions 4-60 px, velocities
around ±4 px/step), and deltas are smaller still. Unnormalized, the MSE loss would be dominated by
whichever dimensions happen to have the largest numbers. Z-scoring (subtract mean, divide by std)
puts every dimension on roughly unit scale, so each one counts about equally in the loss, and the
network sees inputs in the range its default initialization expects.

The statistics are fitted on the TRAIN split only. Fitting on val/test would leak information
about held-out data into training, a mild but real form of data leakage.
"""

from __future__ import annotations

import torch

# Floor for the standard deviation, so a dimension that never varies can't cause a divide-by-zero.
STD_EPS = 1e-6


class Normalizer:
    def __init__(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        delta_mean: torch.Tensor,
        delta_std: torch.Tensor,
    ):
        # Each is a (8,) float32 tensor: one statistic per state dimension.
        self.state_mean = state_mean
        self.state_std = state_std
        self.delta_mean = delta_mean
        self.delta_std = delta_std

    @classmethod
    def fit(cls, states: torch.Tensor) -> Normalizer:
        """Fit from raw train states of shape (N, T+1, 8): N episodes of T+1 states.

        - state_mean / state_std: over every state in every episode.
        - delta_mean / delta_std: over every one-step change, states[:, t+1] - states[:, t].
        - Clamp both stds to at least STD_EPS.
        """

        state_mean = states.mean(dim=(0, 1))
        state_std = states.std(dim=(0, 1)).clamp(min=STD_EPS)

        deltas = states[:, 1:] - states[:, :-1]
        deltas_mean = deltas.mean(dim=(0, 1))
        deltas_std = deltas.std(dim=(0, 1)).clamp(min=STD_EPS)

        return cls(state_mean, state_std, deltas_mean, deltas_std)

    def norm_state(self, s: torch.Tensor) -> torch.Tensor:
        """Raw state (..., 8) -> normalized state (..., 8)."""
        return (s - self.state_mean) / self.state_std

    def denorm_state(self, s: torch.Tensor) -> torch.Tensor:
        """Inverse of norm_state."""
        return s * self.state_std + self.state_mean

    def norm_delta(self, d: torch.Tensor) -> torch.Tensor:
        """Raw delta (..., 8) -> normalized delta (..., 8)."""
        return (d - self.delta_mean) / self.delta_std

    def denorm_delta(self, d: torch.Tensor) -> torch.Tensor:
        """Inverse of norm_delta."""
        return d * self.delta_std + self.delta_mean

    def to(self, device) -> Normalizer:
        return Normalizer(*(t.to(device) for t in self._tensors()))

    def state_dict(self) -> dict[str, torch.Tensor]:
        """For saving inside a checkpoint: the model is useless without the stats it was trained with."""
        names = ["state_mean", "state_std", "delta_mean", "delta_std"]
        return {n: t.detach().cpu() for n, t in zip(names, self._tensors())}

    @classmethod
    def from_state_dict(cls, d: dict[str, torch.Tensor]) -> Normalizer:
        return cls(d["state_mean"], d["state_std"], d["delta_mean"], d["delta_std"])

    def _tensors(self):
        return self.state_mean, self.state_std, self.delta_mean, self.delta_std
