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

from worldmodel.models.parallel_transformer import ParallelTokenTransformer
from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.data.corruption import CorruptionPool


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

    logits = next_frame_logits(model, tokens, actions)
    loss = nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), tokens[:, 1:])

    return loss, logits


def next_frame_logits(model: nn.Module, tokens: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Teacher-forced logits (B, L, 8, 8, K) for frames 1..L of a (B, L+1) window, for any token model.

    The GRU reads frames 0..L-1 and predicts each next frame whole. The transformer predicts in
    raster order, so it also reads frame L (its earlier cells are context for its later cells) and
    takes the whole window. The parallel transformer reads the same frames as the GRU, but has no hidden state.
    """
    if isinstance(model, TokenTransformer):
        return model(tokens, actions)
    if isinstance(model, ParallelTokenTransformer):
        return model(tokens[:, :-1], actions)
    return model(tokens[:, :-1], actions)[0]


def train_step(
    model: nn.Module, 
    optimizer: torch.optim.Optimizer, 
    tokens: torch.Tensor, 
    actions: torch.Tensor, 
    burn_in: int | None = None, 
    p: float = 0.0, 
    generator: torch.Generator | None = None,
    corrupt_max_rate: float = 0.0
) -> float:
    """One gradient update on one batch. Returns the loss as a plain Python float, for logging."""

    model.train()
    optimizer.zero_grad()

    if burn_in is None:
        loss, _ = loss_fn(model, tokens, actions)
    elif corrupt_max_rate > 0:
        loss, _ = corrupted_loss(model, tokens, actions, burn_in, corrupt_max_rate, generator)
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

def corrupted_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    burn_in: int,
    max_rate: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher forcing on inputs corrupted with the model's own 2-step-deep predictions
    (designed 2026-12-17, after feedback training collapsed: objects vanished from ~95% of rollouts).

    tokens:  (B, L+1, 8, 8) int64 true tokens; actions: (B, L) int64; actions[:, t] taken in frame t
    returns: (loss, logits) exactly like loss_fn: logits (B, L, 8, 8, K) from the FINAL pass, loss =
             mean cross-entropy over all L positions against the TRUE tokens[:, 1:]

    Random draws, exactly in this order, on the CPU, then moved to the tokens' device (the tests
    reproduce them):
        r    = torch.rand(B, generator=generator) * max_rate                 # one rate per window
        mask = torch.rand((B, L, 8, 8), generator=generator) < r[:, None, None, None]
        mask[:, :burn_in] = False                                            # the burn-in stays clean
    mask[b, t, i, j] marks input cell (i, j) of input position t (frame t) for corruption.

    Three passes over the whole window, each ONE model call with h=None:
        pass 1 (no grad):  inputs = true frames 0..L-1                       -> P1 = argmax predictions
        pass 2 (no grad):  inputs = true, with P1 swapped in at the marked cells -> P2
        final  (grad):     inputs = true, with P2 swapped in at the SAME marked cells -> logits, loss
    "Swapped in" at input position t means the PREDICTION OF FRAME t, i.e. P[:, t-1] (position t of
    the logits predicts frame t+1). Position 0 has no prediction, but it is inside the burn-in.

    Why it can't spiral like feedback training: P1 is predicted from the truth (one-step errors), P2
    from inputs with one-step errors (about two-step errors), and nothing goes deeper. Only the
    final pass has gradients, so the model is trained to map slightly-wrong inputs to the truth,
    never to make its own inputs easier. Cells where a prediction is right don't change at all, so
    the corruption lands where the model actually errs (changing cells, ghost objects).

    max_rate = 0 marks nothing, so the result must equal loss_fn on the same window (the random
    numbers are still drawn).
    """

    def shift_to_frames(preds: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        # keeps position 0 (since it has no prediction) and shifts the predictions forward by one timestep
        return torch.cat([inputs[:, :1], preds[:, :-1]], dim=1)

    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    B, L, dim1, dim2 = inputs.shape

    # do random draw on CPU before moving it
    r = torch.rand(B, generator=generator) * max_rate
    mask = torch.rand((B, L, dim1, dim2), generator=generator) < r[:, None, None, None]
    mask[:, :burn_in] = False
    mask = mask.to(tokens.device)

    with torch.no_grad():
        # first-pass
        pass1 = model(inputs, actions)[0].argmax(-1)
        x2 = torch.where(mask, shift_to_frames(pass1, inputs), inputs)

        # second-pass
        pass2 = model(x2, actions)[0].argmax(-1)
        x3 = torch.where(mask, shift_to_frames(pass2, inputs), inputs)

    logits, _ = model(x3, actions)
    loss = nn.functional.cross_entropy(logits.permute(0, 4, 1, 2, 3), targets)

    return loss, logits


def masked_corruption_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    replacement: torch.Tensor,
    m: torch.Tensor,
    actions: torch.Tensor,
    corrupt_inputs: bool = True,
    depth: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transformer loss with the m most recent context frames corrupted (designed 2026-12-20).

    tokens:      (B, F, 8, 8) int64 true tokens; frames 0..F-2 are context, frame F-1 is the final one
    replacement: (B, F, 8, 8) int64, aligned with tokens: replacement[b, t] is the corrupted version
                 of frame t. Only the frames marked by m may be read; the others can hold anything.
    m:           (B,) int64, 0 <= m <= F-2. In window b, frames F-1-m[b] .. F-2 are corrupted.
    actions:     (B, F-1) int64
    corrupt_inputs: False = the twin control: the model reads the TRUE tokens everywhere, but the
                 loss skips exactly the same frames. Otherwise the control would train on more targets.
    depth:       (B, F) int64 rollout-depth labels, or None (D50). Passed to the model, and the loss then counts
                 exactly the frames with label 0. Every corrupted frame has a label > 0, but some TRUE frames
                 do too (deep-labelled windows): predicting those would mean reading a frame labelled
                 "generated" while it is being predicted, which never happens in a rollout.
                 Inputs are still replaced according to m alone.
    returns: (loss, logits)
             logits: (B, F-1, 8, 8, K) from ONE model call; logits[:, t] scores frame t+1
             loss:   mean cross-entropy against the TRUE tokens, over all cells of all frames that
                     are not corrupted, frame 0 excluded (it has no prediction). Every such cell in
                     the batch weighs the same, so windows with a small m contribute more cells.

    Why corrupted frames get no loss: the model reads the frame it predicts (raster order). If the
    top half of a deleted ball is in the input and the true bottom half is the target, the loss
    teaches "a ball can start halfway down". The final frame is always clean and always counts.
    """

    _, F, H, W = tokens.shape

    cols = torch.arange(F, device=tokens.device)[None, :]
    corrupt_mask = (cols >= F - 1 - m[:, None]) & (cols <= F - 2)

    if corrupt_inputs:
        frames = tokens.clone()
        frames[corrupt_mask] = replacement[corrupt_mask]
    else:
        frames = tokens

    if depth is not None:
        logits = model(frames, actions, depth=depth)
    else:
        logits = model(frames, actions)

    # The frames that were corrupt do not get included in our loss
    loss_mask = ~corrupt_mask[:, 1:]

    if depth is not None:
        loss_mask &= (depth[:, 1:] == 0)

    cell_losses = nn.functional.cross_entropy(logits[loss_mask].reshape(-1, model.num_codes), tokens[:, 1:][loss_mask].reshape(-1), reduction="none")
    loss = cell_losses.mean()

    return loss, logits


def pool_train_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, pool: CorruptionPool, step: int, corrupt_inputs: bool = True
) -> float:
    """One update on the pool's batch for optimizer step `step`. Returns the loss as a float.

    pool: worldmodel.data.corruption.CorruptionPool (its docstring lists what you can use)
    step: 1-based, as in the training loop: 1, 2, ..., pool.phases * pool.steps_per_phase
    """

    model.train()
    optimizer.zero_grad()

    step_idx = step - 1
    phase_pos = step_idx // pool.steps_per_phase
    batch_idx = step_idx % pool.steps_per_phase

    batch_rows = slice(batch_idx * pool.batch_size, batch_idx * pool.batch_size + pool.batch_size)

    if pool.phase != phase_pos:
        pool.load(phase_pos, model)

    tokens, replacement, m, actions, depth = pool.batch(batch_rows)
    loss, _ = masked_corruption_loss(model, tokens, replacement, m, actions, corrupt_inputs, depth)

    loss.backward()
    optimizer.step()

    return loss.item()
