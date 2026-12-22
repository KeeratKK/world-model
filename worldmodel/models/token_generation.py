"""Step 6: generating frames with the TokenTransformer, using a KV cache inside each frame.

Training predicts all cells in one pass because the true frame is there to read. Generation has to
produce cell c before it can predict cell c+1, so a frame takes 64 predictions one after another.

The cache (agreed 2026-12-20). K and V of a position depend only on that position and earlier ones
(causality), so while a frame is being generated nothing already computed goes stale:

    prefill:  the C context frames and their C actions, 65*C tokens, in one pass. Saves every
              layer's K and V. The last output (at the newest action) predicts cell 0.
    step:     feed ONE generated cell; its query attends to all cached K, V plus its own.
              The output predicts the next cell. 63 steps: cell 63 is never fed, nothing follows it.

When the window slides, every frame gets a new time_emb index, so all cached K and V are stale:
throw the cache away and prefill again for the next frame.

Two existing methods need an optional argument, in token_transformer.py:

    CausalSelfAttention.forward(x, cache=None)     cache: a LayerCache, or None (as now)
    Block.forward(x, cache=None)                   passes it on to the attention

With cache=None both must behave exactly as before (training never uses a cache).

Depth labels (D50, models with model.depth_labels only). Generation has to label its frames the
way training did:

    context frames:       0 if true, min(j, MAX_DEPTH) if it is the j-th frame this rollout generated
    the predicted frame:  always 0, in every `step` (in training the frame being predicted is label 0)

imagine_transformer knows which frames it made, so it builds the labels itself; prefill and generate_frame
take them as `depth` (B, C), None = all true. A model without depth_labels generates exactly as before.
Spec: tests/test_depth_labels.py.

Everything here expects model.eval(); the caller sets it (dropout would corrupt the cache).
"""

from __future__ import annotations

import torch

from worldmodel.models.token_transformer import LayerCache, MAX_DEPTH, TokenTransformer


def prefill(
    model: TokenTransformer, frames: torch.Tensor, actions: torch.Tensor, depth: torch.Tensor | None = None
) -> tuple[torch.Tensor, list[LayerCache]]:
    """Read the context once.

    frames:  (B, C, 8, 8) int64, C <= model.max_frames - 1 (one slot is for the new frame), else ValueError
    actions: (B, C) int64; the last one is taken in the last frame and leads to the new frame
    returns: logits (B, K) for cell 0 of the new frame, and one filled LayerCache per block
    """

    _ ,C, H, W = frames.shape

    if C > model.max_frames - 1:
        raise ValueError(f"Context window C of {C} is greater than {model.max_frames - 1}")

    z = model._embed_sequence(frames, actions, append_last_frame=False, depth=depth)

    caches = [LayerCache((H * W + 1)*C + H * W - 1) for _ in model.blocks]
    for block, cache in zip(model.blocks, caches):
        z = block(z, cache)

    logits = model.head(model.ln_f(z))

    cell_zero_logits = logits[:, -1, :]

    return cell_zero_logits, caches


def step(
    model: TokenTransformer, token: torch.Tensor, cell: int, frame: int, caches: list[LayerCache]
) -> torch.Tensor:
    """Feed one generated cell and predict the next one.

    token: (B,) int64, the code chosen for cell `cell` (raster index 0..62) of the new frame
    frame: the new frame's index in the window (= C, the number of context frames)
    returns: logits (B, K) for cell `cell + 1`; `caches` grow by one position
    """

    B = token.shape[0]

    if model.input_mode == "codebook":
        frame_emb = model.input_proj(model.input_table[(token)])
    else:
        frame_emb = model.input_table(token)

    cell_idx = torch.tensor(cell, device=token.device)
    time_idx = torch.tensor(frame, device=token.device)

    z = (frame_emb + model.cell_emb(cell_idx) + model.time_emb(time_idx))[:, None, :]

    if model.depth_labels:
        z = z + model.depth_emb(torch.tensor(0, device=token.device))

    z = model.dropout_layer(z)

    for block, cache in zip(model.blocks, caches):
        z = block(z, cache)

    logits = model.head(model.ln_f(z))

    return logits[:, -1, :]


def sample_token(
    logits: torch.Tensor, temperature: float, generator: torch.Generator | None = None, top_p: float = 1.0,
) -> torch.Tensor:
    """logits (B, K) -> one code per row, (B,) int64.

    temperature 0: argmax (greedy). temperature > 0: draw from softmax(logits / temperature) with
    torch.multinomial. Negative: ValueError. `generator` must live on the same device as `logits`.
    """

    if generator is not None and generator.device != logits.device:
        raise ValueError(f"Generator and logits must be on the same device")

    if temperature == 0:
        return logits.argmax(dim=-1)

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1.0]")
    
    elif temperature < 0:
        raise ValueError(f"Temperature must be nonnegative, instead got {temperature}")

    probs = torch.softmax(logits / temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # As soon as we get to top_p we are done
        remove_mask = cum_probs - sorted_probs >= top_p

        sorted_probs[remove_mask] = 0.0

        # Map back to original positions
        probs = torch.zeros_like(probs).scatter(-1, sorted_indices, sorted_probs)

    return torch.multinomial(probs, generator=generator, num_samples=1).squeeze(-1)

@torch.no_grad()
def generate_frame(
    model: TokenTransformer,
    frames: torch.Tensor,
    actions: torch.Tensor,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
    top_p: float = 1.0,
    depth: torch.Tensor | None = None
) -> torch.Tensor:
    """The next frame, (B, 8, 8) int64: one prefill, then 63 steps. Arguments as in prefill."""

    B, C, H, W = frames.shape
    cell_zero, caches = prefill(model, frames, actions, depth=depth)

    next_frame_tokens = [sample_token(cell_zero, temperature, generator, top_p)]
    prev_token = next_frame_tokens[0]

    for raster_idx in range(H*W-1):
        next_cell_logits = step(model, prev_token, raster_idx, C, caches)
        next_token = sample_token(next_cell_logits, temperature, generator, top_p)

        next_frame_tokens.append(next_token)
        prev_token = next_token

    next_frame = torch.stack(next_frame_tokens, dim=1)
    next_frame = next_frame.reshape(B, H, W)

    return next_frame


@torch.no_grad()
def imagine_transformer(
    model: TokenTransformer,
    context: torch.Tensor,
    actions: torch.Tensor,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Predict H frames, feeding each generated frame back in. Same contract as the GRU's `imagine`.

    context: (B, C, 8, 8) int64 true frames
    actions: (B, C-1+H) int64; actions[:, j] is taken in sequence frame j (j = 0 is context[:, 0])
    returns: (B, H, 8, 8) int64

    Each new frame is generated from the most recent frames, at most model.max_frames - 1 of them,
    together with the actions taken in exactly those frames.
    """

    B, C, _, _ = context.shape
    _, size = actions.shape

    H = size - C + 1
    generated = []

    depth = torch.zeros((B, C), dtype=torch.long, device=context.device)

    for h in range(H):
        window_size = min(C + h, model.max_frames - 1)

        frames = context[:, -window_size:]
        frame_actions = actions[:, C - window_size + h : C + h]

        frame_depth = depth[:, -window_size:]

        next_frame = generate_frame(model, frames, frame_actions, temperature, generator, top_p, depth=frame_depth)
        generated.append(next_frame)

        context = torch.cat([context, next_frame[:, None, :, :]], dim=1)

        next_depth = min(h + 1, MAX_DEPTH)
        depth = torch.cat([depth, torch.full((B, 1), next_depth, dtype=torch.long, device=context.device)], dim=1)

    imagined_frames = torch.stack(generated, dim=1)
    
    return imagined_frames
