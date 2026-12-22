"""Step 6: a transformer that predicts all 64 cells of the next frame at once (D54).

Why. The raster model picks one cell at a time and every later cell is conditioned on that choice, so an
early wrong pick is never revised. Taking the per-cell mode of its samples closed a large part of the
rollout gap to the GRU. This model learns those per-cell distributions directly.

Design (agreed 2026-12-22):

- Input: only the past. L frames and the L actions taken in them, S = 65*L tokens:

      [frame 0: cells 0..63] [a_0] [frame 1: cells 0..63] [a_1] ... [frame L-1: cells 0..63] [a_{L-1}]

- Output: the output at cell c of frame t predicts cell c of frame t+1. Most cells don't change, so the
  position starts from the content it most often has to repeat. The output at an action is not used.

- Attention is causal BY FRAME: a token sees every token of its own frame (all 64 cells, on both sides, and
  the action) and of all earlier frames. Nothing leaks: the target, frame t+1, comes later. With the raster
  model's per-token causal mask, the cells of frame t could not see a_t, which comes after them.

- Loss: per-cell cross-entropy, as for the GRU. The cells of a frame are predicted independently given
  the past, so this loss is comparable with the GRU's, not with the raster model's.

The frame mask is passed to the attention as `attn_mask`, where it replaces the per-token causal mask.
Spec: tests/test_parallel_transformer.py.
"""

from __future__ import annotations

import torch

from worldmodel.models.token_transformer import CELLS, GRID, TOKENS_PER_FRAME, TokenTransformerBase  # noqa: F401


def frame_causal_mask(num_frames: int, device=None) -> torch.Tensor:
    """(S, S) bool with S = 65 * num_frames. mask[i, j] is True when token i MAY attend to token j, i.e. when
    j's frame is not later than i's frame (an action belongs to the frame it is taken in).

    True = "may attend" is what F.scaled_dot_product_attention expects of a bool mask.
    nn.MultiheadAttention uses the opposite convention, so check which one an example you find is using.
    """

    frame_tokens = torch.arange(num_frames, device=device).repeat_interleave(TOKENS_PER_FRAME)
    mask = frame_tokens[None, :] <= frame_tokens[:, None]

    return mask


class ParallelTokenTransformer(TokenTransformerBase):
    """Arguments: TokenTransformerBase. max_frames counts the frames forward reads (context only, 8)."""

    def forward(self, tokens: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """tokens:  (B, L, 8, 8) int64  frames 0..L-1, WITHOUT the last target frame
        actions: (B, L)       int64  actions[:, t] is taken in frame t
        returns: (B, L, 8, 8, K)     logits[:, t] scores frame t+1

        ValueError if L > max_frames, or if there isn't exactly one action per frame (a caller that passes
        the raster model's L+1 frames would otherwise get wrong predictions silently).
        """

        B, L, H, W = tokens.shape

        if L > self.max_frames:
            raise ValueError(f"Got {L} frames, but max_frames expects {self.max_frames} at most")

        if actions.shape[1] != L:
            raise ValueError(f"Expected exactly {L} actions, but got {actions.shape[1]} instead")

        z = self._embed_sequence(tokens, actions, append_last_frame=False)

        causal_mask = frame_causal_mask(L, z.device)

        for block in self.blocks:
            z = block(z, attn_mask=causal_mask)        

        z = self.ln_f(z)
        logits = self.head(z)

        logits = logits.reshape(B, L, TOKENS_PER_FRAME, self.num_codes)
        logits = logits[:, :, :CELLS, :] # dont skipt the first set of 64 this time because every cell output predicts corresponding next frames cell
        logits = logits.reshape(B, L, GRID, GRID, self.num_codes)

        return logits


@torch.no_grad()
def imagine_parallel(model, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Predict H frames, feeding each predicted frame back in. Same contract as `imagine`.

    context: (B, C, 8, 8) int64 true frames
    actions: (B, C-1+H) int64; actions[:, j] is taken in sequence frame j (j = 0 is context[:, 0])
    returns: (B, H, 8, 8) int64

    Every step reads the most recent frames, at most model.max_frames of them, with the actions taken in
    exactly those frames, and takes the argmax of every cell of the new frame: one forward pass per frame,
    no cache. Expects model.eval(); the caller sets it.
    """

    B, C, _, _ = context.shape
    _, size = actions.shape

    H = size - C + 1
    generated = []

    for h in range(H):
        window_size = min(h + C, model.max_frames)

        frames = context[:, -window_size:]
        frame_actions = actions[:, C - window_size + h : C + h]

        logits = model(frames, frame_actions)

        next_frame = logits[:, -1].argmax(dim=-1)

        generated.append(next_frame)

        context = torch.cat([context, next_frame[:, None, :, :]], dim=1)

    return torch.stack(generated, dim=1)
