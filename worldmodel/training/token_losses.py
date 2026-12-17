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


def train_step(
    model: nn.Module, 
    optimizer: torch.optim.Optimizer, 
    tokens: torch.Tensor, 
    actions: torch.Tensor, 
    burn_in: int | None = None, 
    p: float = 0.0, 
    generator: torch.Generator | None = None
) -> float:
    """One gradient update on one batch. Returns the loss as a plain Python float, for logging."""

    model.train()
    optimizer.zero_grad()

    if burn_in is None:
        loss, _ = loss_fn(model, tokens, actions)
    else:
        loss, _ = feedback_loss(model, tokens, actions, burn_in, p, generator)

    loss.backward()
    optimizer.step()

    return loss.item()


def feedback_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    burn_in: int,
    p: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 2 of the plan: per-cell cross-entropy on a window where the model, after a burn-in,
    is fed its own argmax predictions (scheduled sampling, Bengio et al. 2015, arXiv:1506.03099).

    tokens:  (B, C+N+1, 8, 8) int64 true tokens; C = burn_in, N = number of feedback steps
    actions: (B, C+N)         int64; actions[:, t] is taken in frame t
    p:       probability that a feedback step's input is the model's prediction (else the truth)
    returns: (loss, logits)
             logits: (B, C+N, 8, 8, K), position t = the prediction of frame t+1 (as in loss_fn)
             loss:   mean cross-entropy over ALL C+N positions against tokens[:, 1:], burn-in
                     positions included (agreed 2026-12-16: keeps one-step skill on clean inputs)

    The window is processed like `imagine`, but with gradients:
    1. Burn-in: ONE call on the true frames 0..C-1 with actions 0..C-1 (h=None).
    2. Feedback steps k = 0..N-1, one call each with the single frame C+k and action C+k, carrying h.
       The input frame is chosen per window, for the whole frame:
           the argmax of the previous position's logits   where use_pred[:, k] is True
           the true tokens[:, C+k]                         otherwise
    The coin flips, exactly (the tests reproduce them):
           use_pred = torch.rand((B, N), generator=generator) < p
       drawn ONCE on the CPU before any model call, then moved to the tokens' device.

    With p = 0 every input is the truth, so the result must equal loss_fn on the same window: the
    control run is this function with p = 0. Gradients flow through h across the steps, but not
    through the argmax (not differentiable); stage 3 (straight-through) changes exactly that.
    """

    B, steps, _, _ = tokens.shape
    N = steps - burn_in - 1

    # Feed in true first C frames/actions
    burn_logits, burn_h = model(tokens[:, :burn_in], actions[:, :burn_in])

    use_pred = torch.rand((B, N), generator=generator) < p
    use_pred = use_pred.to(tokens.device)

    all_logits = [burn_logits]

    prev_pred = burn_logits[:, -1].argmax(dim=-1)[:, None]
    prev_h = burn_h
    for k in range(N):
        true_frame = tokens[:, burn_in + k : burn_in + k + 1]
        input_frame = torch.where(use_pred[:, k, None, None, None], prev_pred, true_frame)

        prev_logits, prev_h = model(input_frame, actions[:, burn_in + k : burn_in + k + 1], prev_h)

        all_logits.append(prev_logits)
        prev_pred = prev_logits[:, -1].argmax(dim=-1)[:, None]

    logits = torch.cat(all_logits, dim=1)
    loss = nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:])

    return loss, logits