"""Step 7: the world model as a game. One key press in, one imagined frame out.

`imagine_parallel` gets all its actions up front. A player decides each action only after seeing the previous
frame, so here the same rollout is turned inside out: the object remembers the recent past, and every call to
`step` adds one action and one frame to it.

What it remembers, with C = model.max_frames (8):

    reset:       frames  f1 f2 ... f7 f8      8 real frames
                 actions a1 a2 ... a7         one fewer: nobody has acted in f8 yet
    step(key):   the key is a8, the action taken in f8. The model reads f1..f8 with a1..a8 and predicts f9.
    next step:   reads f2..f9 with a2..a9, and so on. After 8 steps no real frame is left.

Spec: tests/test_dream.py.
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel.data.frames import frames_to_float  # noqa: F401
from worldmodel.models.autoencoder import to_image  # noqa: F401


class DreamGame:
    """The game, running inside the transformer. No simulator.

    model:     a ParallelTokenTransformer in eval mode
    tokenizer: the frozen VQVAE in eval mode (encode_indices, decode_indices)
    device:    where both live
    """

    def __init__(self, model, tokenizer, device):

        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.num_imagined = 0  # imagined frames since the last reset; the window shows it

        self.context = self.actions = None
        self.C = None

    def _tokens_to_image(self, tokens: torch.Tensor) -> np.ndarray:

        img = self.tokenizer.decode_indices(tokens[-1:])
        img = to_image(img)
        img = img.permute(0, 2, 3, 1).squeeze(0)
        img = (img * 255).round().to(torch.uint8)

        return img.cpu().numpy()

    def reset(self, frames: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Forget everything and start from real frames.

        frames:  (C, 64, 64, 3) uint8, the last C frames from the simulator, oldest first
        actions: (C-1,) ints, actions[j] was taken in frames[j]
        returns: (64, 64, 3) uint8, the LAST real frame after a trip through the tokenizer (how the model
                 sees it)
        """
        
        # Create tensor of form (B, 3, 64, 64)
        imgs = torch.from_numpy(frames)
        imgs = imgs.permute(0, 3, 1, 2)
        imgs = frames_to_float(imgs).to(self.device)

        tokens = self.tokenizer.encode_indices(imgs) 

        # Reset class variables
        self.context = tokens[None, :, :, :]
        self.actions = torch.from_numpy(actions).long().to(self.device)[None, :]
        self.num_imagined = 0
        self.C = tokens.shape[0]

        # Decode last real frame and turn to image of form (64, 64, 3)
        return self._tokens_to_image(tokens)

    @torch.no_grad()
    def step(self, action: int) -> np.ndarray:
        """Take `action` in the newest frame and imagine the next one.

        returns: (64, 64, 3) uint8, the imagined frame. Adds 1 to num_imagined.
        Raises RuntimeError if reset was never called.
        """

        if self.context is None or self.actions is None:
            raise RuntimeError("Reset was never called")
        
        action_tensor = torch.tensor([[action]], dtype=torch.long, device=self.device)
        self.actions = torch.cat([self.actions, action_tensor], dim=1)

        logits = self.model(self.context, self.actions)
        next_tokens = logits[:, -1].argmax(dim=-1)
        self.context = torch.cat([self.context, next_tokens.unsqueeze(1)], dim=1) 

        self.context = self.context[:, -self.C:]
        self.actions = self.actions[:, -self.C+1:]

        imagined_image = self._tokens_to_image(next_tokens)
        self.num_imagined += 1

        return imagined_image
