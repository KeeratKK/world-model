"""Step 5: the training objective for the token dynamics models (TokenGRU now, the transformer in step 6).

Stage 1 of the agreed plan is TEACHER FORCING: the model sees the true tokens of frames 0..L-1
and predicts frames 1..L, all in one call. Later stages (feeding back argmax / straight-through
predictions) reuse the same per-cell cross-entropy, only the inputs change.

Cross-entropy here: each of the 64 cells of each predicted frame is a 512-way classification,
with the true next token as the label. The mean over all B * L * 64 cells is the loss. PyTorch's
`F.cross_entropy` wants the class dimension at position 1, or a flat (N, K) input with (N,)
targets; our logits have K last. Either reshape or permute, but check which one keeps every
cell's logits paired with that same cell's target.
"""

from __future__ import annotations

import torch
from torch import nn


def loss_fn(model: nn.Module, tokens: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean per-cell cross-entropy for next-frame prediction, with teacher forcing.

    tokens:  (B, L+1, 8, 8) int64 true tokens for a window
    actions: (B, L)         int64; actions[:, t] is taken in frame t and leads to frame t+1
    returns: (loss, logits)
             loss:   scalar tensor (with gradients)
             logits: (B, L, 8, 8, K), returned so validation can compute accuracies without a
                     second forward pass

    The model gets tokens[:, :-1] and all L actions in one call with h=None; the targets are
    tokens[:, 1:]. Same structure as `loss_fn` in state_losses.py.
    """

    logits, _ = model(tokens[:, :-1], actions)
    loss = nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:])

    return loss, logits


def train_step(model: nn.Module, optimizer: torch.optim.Optimizer, tokens: torch.Tensor, actions: torch.Tensor) -> float:
    """One gradient update on one batch. Returns the loss as a plain Python float, for logging."""

    model.train()
    optimizer.zero_grad()

    loss, _ = loss_fn(model, tokens, actions)

    loss.backward()
    optimizer.step()

    return loss.item()
