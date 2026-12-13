"""Frame data for step 4 (tokenizer): whole splits as one uint8 array, and random training batches.

Memory plan (D21): a split's frames are loaded once as uint8, channels-first, and kept that way
(train is about 2.5 GB). Only the sampled batch is converted to float. Converting the whole split
to float32 would take about 10 GB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from worldmodel.data.episodes import split_paths


def load_split_frames(root: str | Path, split: str) -> np.ndarray:
    """Return every frame of every episode in a split as one uint8 array (M, 3, H, W).

    - M = N * (T+1): all T+1 frames of each episode, including the reset frame.
    - Episode-major, in manifest order: episode 0's frames 0..T, then episode 1's, and so on.
      This is the same order as `load_split_states(root, split)[0].reshape(-1, 8)`, so row i of
      both describes the same moment. The linear probe in step 4 relies on this.
    - Channels-first (PyTorch's conv layout), while the files store (T+1, H, W, 3).
    - Stays uint8: no float conversion here.
    """

    paths = split_paths(root, split)

    if not paths:
        raise ValueError(f"No episodes found for split: {split}")

    N = len(paths)

    with np.load(paths[0], allow_pickle=False) as z:
        temp = z["frames"]
    
    num_frames, height, width, channels = temp.shape

    all_frames = np.empty(
        (N * num_frames, channels, height, width),
        dtype=np.uint8
    )

    for indx, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            frames = z["frames"]

        start_indx = indx * num_frames
        end_indx = start_indx + num_frames

        all_frames[start_indx:end_indx] = frames.transpose(0, 3, 1, 2)

    return all_frames


def frames_to_float(frames: torch.Tensor) -> torch.Tensor:
    """uint8 frames in [0, 255] -> float32 in [0, 1], same shape and device.

    Raise TypeError unless the input is uint8. This catches converting twice, which silently
    gives images in [0, 1/255] that look black and train a model on nearly nothing.
    """

    if frames.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 frames, got {frames.dtype}")

    frames = frames.to(dtype=torch.float32) / 255.0

    return frames


def sample_frames(frames: torch.Tensor, batch_size: int, generator: torch.Generator) -> torch.Tensor:
    """A random training batch: float32 (B, 3, H, W) in [0, 1], on the same device as `frames`.

    `frames` is a whole split (M, 3, H, W) uint8 tensor, possibly on the GPU.
    - Indices are uniform over all M frames, drawn with replacement.
    - Draw the indices on the CPU with `generator`, then move them to the frames' device (same
      pattern as `sample_windows`), so a seed gives the same batches on any device.
    - Index first, convert second: convert only the B sampled frames to float.
    """

    num_frames = len(frames)
    indices = torch.randint(0, 
                num_frames, 
                (batch_size, ),
                generator=generator,
                device="cpu"
    )

    indices = indices.to(frames.device)

    batch = frames[indices]
    batch = frames_to_float(batch)

    return batch
