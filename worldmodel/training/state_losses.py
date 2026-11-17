"""Step 3: the training objective for the state dynamics models.

Training uses TEACHER FORCING: at every timestep the model gets the TRUE state as input, even
though at test time (`rollout`) it gets its own predictions. This is fast and stable, but it means
the model never practises recovering from its own mistakes. The mismatch is called exposure bias,
and the gap between the one-step error and the rollout error measures it. We train with plain
teacher forcing first and look at the size of that gap before deciding whether to fix it.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.data.normalize import Normalizer

def loss_fn(model: nn.Module, norm: Normalizer, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Mean squared error between predicted and true NORMALIZED deltas, averaged over everything.

    states:  (B, L+1, 8) RAW true states for a window
    actions: (B, L)      actions[:, t] takes states[:, t] to states[:, t+1]
    returns: a scalar tensor (with gradients)

    The model sees states[:, :-1] (the L states that each have a following state) together with all
    L actions, all in one call with h=None, and predicts L deltas.
    """

    pred_deltas, _ = model(norm.norm_state(states[:, :-1]), actions, None)
    true_deltas = norm.norm_delta(states[:, 1:] - states[:, :-1])

    return torch.nn.functional.mse_loss(pred_deltas, true_deltas)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    norm: Normalizer,
    states: torch.Tensor,
    actions: torch.Tensor,
) -> float:
    """One gradient update on one batch. Returns the loss as a plain Python float, for logging."""

    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model, norm, states, actions)
    loss.backward()
    optimizer.step()

    return loss.item()