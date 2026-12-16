"""Step 5: token-level metrics for the dynamics models.

Cross-entropy alone is misleading here: ~89% of cells are background and most cells don't change
between frames, so a model that copies the current frame gets a low loss and a high accuracy
while getting every ball cell wrong (the token version of the "background plateau"). So besides
accuracy on all cells we report:

- object cells:  cells whose TRUE NEXT frame contains part of the agent or the ball. Defined from
                 the true state by geometry (`object_cell_masks`), so it depends on neither the
                 tokenizer nor the model.
- changed cells: cells whose true next token differs from the current token. Did the model
                 predict the motion?

The copy-the-current-frame baseline (pred = current tokens) puts those numbers in context: its
changed-cell accuracy is 0 by construction, and its all-cell accuracy is the share of cells that
don't change.

These are the step 5 metrics that don't need decoding. Position error (decode + palette centroid,
D18/D28) comes on top of them for rollouts.
"""

from __future__ import annotations

import torch

# Indices into the 8-vector state (physics.State.as_vector), [x, y] each.
AGENT_POS = slice(0, 2)
BALL_POS = slice(4, 6)


def object_cell_masks(
    states: torch.Tensor,
    agent_radius: float = 5.0,
    ball_radius: float = 4.0,
    grid: int = 8,
    cell: int = 8,
) -> torch.Tensor:
    """Which token cells contain at least one rendered pixel of each body.

    states:  (..., 8) true states, any leading shape (e.g. (E, T+1) for a whole split)
    returns: (..., 2, grid, grid) bool; [..., 0, i, j] is the agent, [..., 1, i, j] the ball.
             i is the cell ROW (y) and j the cell COLUMN (x).

    Exactly the renderer's rule (worldmodel/env/render.py): pixel (r, c) has its centre at
    (c + 0.5, r + 0.5) and is coloured if that centre is within the radius (<=). A cell counts if
    ANY of its pixel centres is within the radius, so a disc that clips a cell's corner without
    colouring a pixel there does not count. Arena units = pixels (arena 64, image 64).
    """

    cols = torch.arange(grid, device=states.device, dtype=states.dtype)
    rows = torch.arange(grid, device=states.device, dtype=states.dtype)

    x_min = cols * cell + 0.5
    x_max = (cols * cell + cell) - 0.5

    y_min = rows * cell + 0.5
    y_max = (rows * cell + cell) - 0.5

    agent_pos = states[..., AGENT_POS]
    ball_pos = states[..., BALL_POS]
    positions = torch.stack([agent_pos, ball_pos], dim=-2)

    clamped_x = torch.floor(positions[..., 0]) + 0.5
    clamped_y = torch.floor(positions[..., 1]) + 0.5

    closest_x = torch.clamp(clamped_x[..., None], min=x_min, max=x_max)
    closest_y = torch.clamp(clamped_y[..., None], min=y_min, max=y_max)

    dx_sq = (positions[..., 0, None] - closest_x) ** 2
    dy_sq = (positions[..., 1, None] - closest_y) ** 2

    dist_sq = dy_sq[..., :, :, None] + dx_sq[..., :, None, :]

    mask = ( dist_sq <= (torch.tensor([agent_radius, ball_radius], device=states.device, dtype=states.dtype)[..., None, None] ** 2) )

    return mask


class AccuracyCounter:
    """Accumulates token accuracies over batches: all cells, object cells, changed cells.

    Counts, not per-batch means, are summed: batches have different numbers of object and changed
    cells, so averaging per-batch accuracies would weight them wrongly (the mean of ratios is not
    the ratio of sums).

    Usage:
        counter = AccuracyCounter()
        for ...:
            counter.update(pred, target, current, object_mask)
        counter.summary()  # {"acc_all": ..., "acc_object": ..., "acc_changed": ...}
    """

    def __init__(self):
        self.correct = {"all": 0, "object": 0, "changed": 0}
        self.total = {"all": 0, "object": 0, "changed": 0}

    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        current: torch.Tensor,
        object_mask: torch.Tensor,
    ) -> None:
        """Add one batch.

        pred:        (..., 8, 8) int64 predicted next tokens (e.g. logits.argmax(-1))
        target:      (..., 8, 8) int64 true next tokens
        current:     (..., 8, 8) int64 tokens of the frame the prediction was made from
        object_mask: (..., 8, 8) bool, cells of the TRUE NEXT frame containing either body
                     (object_cell_masks(next_states).any(dim=-3))

        Store plain Python ints (`.item()`), not tensors: no device memory or autograd graph is
        kept alive between batches (DECISIONS pitfall: logging dicts must hold numbers).
        """

        all_correct = pred == target
        changed_mask = target != current
        
        self.correct["all"] += all_correct.sum().item()
        self.total["all"] += all_correct.numel()

        self.correct["object"] += (all_correct & object_mask).sum().item()
        self.total["object"] += object_mask.sum().item()

        self.correct["changed"] += (all_correct & changed_mask).sum().item()
        self.total["changed"] += changed_mask.sum().item()

    def summary(self) -> dict[str, float]:
        """{"acc_all", "acc_object", "acc_changed"} as floats; NaN for a category with no cells."""

        return {
            f"acc_{key}" : (
                self.correct[key] / self.total[key] if self.total[key] > 0 else float("NaN")
            )
            for key in self.correct
        }
