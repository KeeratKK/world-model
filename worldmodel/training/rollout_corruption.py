"""Step 6: training the parallel transformer on its own rollouts, up to 8 frames deep (designed 2026-12-22).

In a rollout the model reads frames it generated itself. Here some training windows end in m generated
frames, made as a rollout makes them: start from 8 true frames, predict m steps with the true actions, keep
the newest 8 frames. The errors compound as they do at rollout step m + 1.

    m = 0      50% of windows   all 8 input frames true
    m = 1..7   25%              8 - m true frames, then m generated ones
    m = 8      25%              all 8 generated, as at every rollout step from 9 on

All 8 predictions count, always against the TRUE next frame. The raster model had to skip corrupted frames
because it reads the frame it predicts (D47); the parallel model never does.

Why at most 8 (600 val windows, the 20k-step model): 8 steps deep the frames are 1.5 / 1.0 px off (agent /
ball, median) and 7% are more than 4 px off, so the true next frame is still within reach. At 16 steps it is
~30%, the unreachable-target regime in which feedback training erased the objects (D38).

Known risk: at m = 8 the newest frame is ~5.6x further off than the oldest (agent), at rollout step 24 only
1.4x. Training exaggerates how much better older frames are, which could teach a lag (D52).

The twin control draws the same windows and the same m, but reads the true frames.
Spec: tests/test_rollout_corruption.py.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.models.parallel_transformer import imagine_parallel  # noqa: F401


def sample_num_generated(
    batch_size: int, max_m: int, p_clean: float, p_full: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """m for every window: (B,) int64 on the CPU.

    m = 0 with probability p_clean, m = max_m with probability p_full, otherwise uniform over 1..max_m - 1.
    """

    u = torch.rand(batch_size, generator=generator)
    partial = torch.randint(1, max_m, (batch_size, ), generator=generator)

    m = torch.where(u < p_clean, 0, torch.where(u >= 1 - p_full, max_m, partial))

    return m


def rollout_windows(model: nn.Module, tokens: torch.Tensor, actions: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """The 8 frames each window's input holds after m rollout steps: (B, C, 8, 8) int64, C = model.max_frames.

    tokens:  (B, C + M + 1, 8, 8) true frames 0 .. C+M (M = the largest m allowed)
    actions: (B, C + M), actions[:, t] taken in frame t
    m:       (B,) int64 on the tokens' device, 0 <= m <= M

    Window b holds frames m[b] .. m[b]+C-1. Those before frame C are true; frame C+j is the (j+1)-th frame of
    a rollout from the true frames 0..C-1 with the true actions.
    """

    B, _, _, _ = tokens.shape
    C = model.max_frames

    max_m = m.max().item()

    if max_m == 0:
        return tokens[:, :C].clone()

    prev_training = model.training

    try:
        model.eval()

        # only generate for the ones that require it
        need_imagine = m > 0
        valid_context = tokens[need_imagine, :C]
        valid_actions = actions[need_imagine, :C - 1 + max_m]

        rollouts = imagine_parallel(model, valid_context, valid_actions)
        valid_frames = torch.cat([valid_context, rollouts], dim=1)

        # Get each C-frame rollout
        batch_indices = torch.arange(need_imagine.sum(), device=tokens.device)[:, None]
        indices = m[need_imagine][:, None] + torch.arange(C, device=tokens.device)

        valid_windows = valid_frames[batch_indices, indices]
        
    finally:
        model.train(prev_training)

    windows = tokens[:, :C].clone()
    windows[need_imagine] = valid_windows

    return windows


def rollout_corrupted_loss(
    model: nn.Module, tokens: torch.Tensor, actions: torch.Tensor, m: torch.Tensor, corrupt_inputs: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean per-cell cross-entropy of all C predictions of the windows above, against the true next frames.

    tokens, actions, m: as rollout_windows
    corrupt_inputs: False = the twin control: the TRUE frames m .. m+C-1 as input, same actions and targets,
                    and nothing is generated
    returns: (loss, logits), logits (B, C, 8, 8, K) from one model call with gradients. In window b,
             logits[b, t] scores frame m[b] + t + 1.
    """

    B, _, _, _ = tokens.shape
    C = model.max_frames

    batch_indices = torch.arange(B, device=tokens.device)[:, None]
    start_indices = torch.arange(C, device=tokens.device)

    if corrupt_inputs:
        windows = rollout_windows(model, tokens, actions, m)

    else:
        indices = start_indices + m[:, None]
        windows = tokens[batch_indices, indices]

    window_actions = actions[batch_indices, m[:, None] + start_indices]

    # targets
    targets = tokens[batch_indices, start_indices + m[:, None] + 1]

    logits = model(windows, window_actions)
    loss = nn.functional.cross_entropy(logits.reshape(-1, model.num_codes), targets.reshape(-1))

    return loss, logits


def rollout_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    m: torch.Tensor,
    corrupt_inputs: bool = True,
) -> float:
    """One gradient update. Returns the loss as a float."""
    model.train()
    optimizer.zero_grad()
    loss, _ = rollout_corrupted_loss(model, tokens, actions, m, corrupt_inputs)
    loss.backward()
    optimizer.step()
    return loss.item()
