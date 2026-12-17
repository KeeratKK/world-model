"""Step 4: reconstruction metrics that look at the objects, not just the pixels.

Why not just pixel MSE: the objects cover ~3% of the frame, so a reconstruction that is a perfect
empty arena already has a tiny MSE (the "background plateau", see DECISIONS pitfalls). These
metrics ask the questions we actually care about, per object:

- IoU:      do the reconstructed object's pixels overlap the true ones?
- position: is its centre in the right place? (this is what the dynamics model must get right)
- missing:  did it vanish completely?

How pixels become objects: our frames contain exactly 3 colours (background, agent, ball), so
each reconstructed pixel is assigned to the nearest palette colour. That is environment-specific
on purpose; it gives exact object masks without a segmentation model. The same metrics come back
in step 8, on imagined rollouts.

Reference: runs/loss_comparison/compare_losses.py (`to_class`, `metrics`) computes all of this in
a throwaway form. Write your own clean version against tests/test_recon_metrics.py.
"""

from __future__ import annotations

import torch

from worldmodel.env.render import AGENT_COLOR, BACKGROUND_COLOR, BALL_COLOR

# Row k is the colour of class k, in [0, 1]. Class 0 = background, 1 = agent, 2 = ball.
PALETTE = torch.tensor([BACKGROUND_COLOR, AGENT_COLOR, BALL_COLOR], dtype=torch.float32) / 255
OBJECTS = {"agent": 1, "ball": 2}


def palette_classes(img: torch.Tensor) -> torch.Tensor:
    """Assign every pixel to its nearest palette colour.

    img: (B, 3, H, W) images in [0, 1], on any device
    returns: (B, H, W) long tensor of class indices (0 = background, 1 = agent, 2 = ball)

    "Nearest" = smallest squared Euclidean distance in RGB.
    """

    palette = PALETTE.to(img.device)

    diff = img.unsqueeze(1) - palette[None, :, :, None, None]
    distances = (diff ** 2).sum(dim=2)

    return distances.argmin(dim=1)


def object_positions(img: torch.Tensor) -> torch.Tensor:
    """Each object's position read off a frame: the centroid of its palette mask, in STATE coordinates.

    img:     (N, 3, H, W) images in [0, 1] (decoder output through `to_image`, or real frames / 255)
    returns: (N, 2, 2) float32, [:, i] = (x, y) of object i in OBJECTS order (agent, ball);
             NaN for both coordinates when the object has no pixels in that frame.

    This is how step 5-8 rollouts get positions (D28: decode + palette centroid, ~0.12 px noise,
    vs ~0.6 px for the linear probe). The errors are then measured against the TRUE STATES, so the
    token models land on the same px scale as the step 3 state models.

    State coordinates are not pixel indices: the renderer colours pixel (row r, col c) by testing its
    CENTRE, (x, y) = (c + 0.5, r + 0.5) (see `render`; the arena is 64 units for 64 px). So a mask's
    centroid in state units is its mean column + 0.5 and its mean row + 0.5. (object_metrics could
    skip this: it compares two centroids, so the offset cancels.)

    Hint: object_metrics already computes centroids. Here you need a NaN instead of a clamp for
    empty masks, and the result as one stacked tensor.
    """

    _, _, H, W = img.shape
    palettes_assigned = palette_classes(img)

    xs = torch.arange(W, device=img.device, dtype=torch.float32).view(1, 1, W)
    ys = torch.arange(H, device=img.device, dtype=torch.float32).view(1, H, 1)

    positions = []

    for obj_class in OBJECTS.values():
        mask = palettes_assigned == obj_class

        pixel_count = mask.sum(dim=(1,2))
        valid = pixel_count > 0

        centroid_x = (mask * xs).sum(dim=(1, 2)) / pixel_count.clamp(min=1)
        centroid_y = (mask * ys).sum(dim=(1, 2)) / pixel_count.clamp(min=1)

        centroid = torch.stack([centroid_x + 0.5, centroid_y + 0.5], dim=-1)

        centroid[~valid] = float("NaN")

        positions.append(centroid)
  
    return torch.stack(positions, dim=1)


def object_metrics(recon: torch.Tensor, true: torch.Tensor) -> dict[str, float]:
    """Per-object reconstruction quality, averaged over the batch.

    recon, true: (B, 3, H, W) images in [0, 1] (pass the reconstruction through `to_image` first).

    Returns a dict of plain Python floats with 3 keys per object in OBJECTS, e.g. for the agent:
        agent_iou:        |pred & true| / |pred | true| of the object's pixel masks, averaged over
                          the frames where the object is present in `true`. (Frames without it
                          are skipped, so a correct "nothing there" doesn't count as IoU 0/0.)
        agent_pos_err_px: Euclidean distance in pixels between the centroids of the predicted and
                          the true mask, averaged over the frames where BOTH masks are non-empty.
                          float("nan") if there is no such frame.
        agent_missing:    fraction of the frames with the object present in `true` whose
                          predicted mask is empty. (The object vanished.)
    If no frame contains the object in `true`, iou and missing are float("nan") too.

    Centroid convention: x = column index, y = row index, in pixels; the centroid of a mask is
    the mean (x, y) over its pixels. Pixel (row 0, col 0) is at (0, 0).
    """

    pred_classes = palette_classes(recon)
    true_classes = palette_classes(true)

    metrics = {}

    _, H, W = pred_classes.shape

    # Broadcast these so its easy to multiply with pred and true masks
    xs = torch.arange(W, device=recon.device).view(1, 1, W)
    ys = torch.arange(H, device=recon.device).view(1, H, 1)

    for obj_name, obj_class in OBJECTS.items():
      
      pred_mask = pred_classes == obj_class
      true_mask = true_classes == obj_class

      # Calculate IOU
      intersection = (pred_mask & true_mask).sum(dim=(1, 2))
      union = (pred_mask | true_mask).sum(dim=(1, 2))

      iou = intersection / union.clamp(min = 1)

      pixel_count_pred = pred_mask.sum(dim=(1, 2))
      pixel_count_true = true_mask.sum(dim=(1, 2))

      obj_iou = iou[pixel_count_true > 0].mean() if (pixel_count_true > 0).any() else float("nan")

      # Calculate Agent Missing
      pred_missing = (pixel_count_true > 0) & (pixel_count_pred == 0)
      obj_missing = pred_missing[pixel_count_true > 0].float().mean() if (pixel_count_true > 0).any() else float("nan")

      # Calculate Agent Pos Error
      centroid_pred_x = (pred_mask * xs).sum(dim=(1, 2)) / pixel_count_pred.clamp(min = 1)
      centroid_pred_y = (pred_mask * ys).sum(dim=(1, 2)) / pixel_count_pred.clamp(min = 1)

      centroid_true_x = (true_mask * xs).sum(dim=(1, 2)) / pixel_count_true.clamp(min = 1)
      centroid_true_y = (true_mask * ys).sum(dim=(1, 2)) / pixel_count_true.clamp(min = 1)

      dx = centroid_pred_x - centroid_true_x
      dy = centroid_pred_y - centroid_true_y

      pos_err = torch.stack([dx, dy], -1).norm(dim=-1)

      both_objs_exist = (pixel_count_true > 0) & (pixel_count_pred > 0)
      obj_pos_err = pos_err[both_objs_exist].mean() if both_objs_exist.any() else float("nan")

      # Add all metrics to the dict to return
      metrics[f"{obj_name}_iou"] = obj_iou.item() if isinstance(obj_iou, torch.Tensor) else obj_iou
      metrics[f"{obj_name}_pos_err_px"] = obj_pos_err.item() if isinstance(obj_pos_err, torch.Tensor) else obj_pos_err
      metrics[f"{obj_name}_missing"] = obj_missing.item() if isinstance(obj_missing, torch.Tensor) else obj_missing

    return metrics
