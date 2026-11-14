"""Draw a physics State as an RGB image using only NumPy (no window, so it runs headless)."""

from __future__ import annotations

import numpy as np

from worldmodel.env.physics import PhysicsConfig, State

BACKGROUND_COLOR = (20, 20, 30)
AGENT_COLOR = (60, 140, 255)
BALL_COLOR = (255, 150, 40)


def render(state: State, cfg: PhysicsConfig, image_size: int = 64) -> np.ndarray:
    """Return a (image_size, image_size, 3) uint8 image. Row index is y and column index is x."""
    
    scale = image_size / cfg.arena_size
    # World coordinates of each pixel's centre.
    ys, xs = (np.mgrid[0:image_size, 0:image_size] + 0.5) / scale

    img = np.empty((image_size, image_size, 3), dtype=np.uint8)
    img[:] = BACKGROUND_COLOR
    # The agent is drawn last, so it appears on top if the two ever overlap.
    for pos, radius, color in (
        (state.ball_pos, cfg.ball_radius, BALL_COLOR),
        (state.agent_pos, cfg.agent_radius, AGENT_COLOR),
    ):
        mask = (xs - pos[0]) ** 2 + (ys - pos[1]) ** 2 <= radius**2
        img[mask] = color
    return img
