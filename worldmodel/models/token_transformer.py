"""Step 6: a causal transformer over frozen-tokenizer tokens, the main dynamics model (D3).

Design (agreed 2026-12-18, step 6 discussion):

- Sequence layout. A window of F = L+1 frames and L actions becomes one token sequence:

      [frame 0: cells 0..63] [a_0] [frame 1: cells 0..63] [a_1] ... [a_{L-1}] [frame L: cells 0..63]

  65 tokens per frame (64 cells in raster order, row-major like `tokens.reshape(..., 64)`, then the
  action taken in that frame). The last frame has no action: S = 65*L + 64 tokens.

- Raster-order prediction (IRIS, Micheli et al. 2023). Position i predicts token i+1, so cell c of
  frame t+1 is predicted from every earlier frame and action AND cells 0..c-1 of frame t+1. Unlike
  the GRU's 64 independent per-cell distributions, the cells of a frame are predicted jointly: once
  the ball has been placed, the rest of the frame knows where it is.

- Factorized positions: embedding(token) + cell_emb[slot] + time_emb[frame index in the window].
  slot = 0..63 for cells, 64 for the action token. Time counts frames from the START OF THE WINDOW
  (0..F-1), never from the start of the episode, so a sliding window looks the same everywhere.

- Targets: only frame tokens of frames 1..L. Not frame 0 (no history: it would be an image prior,
  not dynamics) and not actions (given, never modelled; our policy is uniform random anyway).

- Interface. `forward` returns the same thing as the GRU's teacher-forced call, so loss_fn,
  validate and AccuracyCounter work unchanged:

      logits = model(tokens, actions)
          tokens:  (B, L+1, 8, 8) int64  true (or corrupted) tokens of frames 0..L
          actions: (B, L)         int64  actions[:, t] is taken in frame t
          logits:  (B, L, 8, 8, K)       logits[:, t] scores frame t+1, every cell given its causal
                                         prefix (teacher forcing)

  Note the difference from TokenGRU: the transformer READS the frame it predicts (its earlier cells
  are context for its later cells), so it takes L+1 frames, not L, and returns no hidden state.

- Generation (greedy / sampled, with a KV cache) comes next, after teacher-forced training works.
  Keep the attention a separate module so the cache can be added there without touching the rest.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.env.physics import NUM_ACTIONS

GRID = 8
CELLS = GRID * GRID  # 64
TOKENS_PER_FRAME = CELLS + 1  # 64 cells + 1 action
MAX_DEPTH = 5  # rollout-depth labels: 0 = true frame, 1..4 generated steps deep, 5 = five or more (D50)

class LayerCache:
    """The keys and values one attention layer has computed so far in this frame.

    k, v: (B, n_heads, S_so_far, d_head), or None while empty.

    append(k_new, v_new) adds the new positions along the sequence axis, stores the result, and
    returns the full (k, v), which is what the attention then uses.
    """

    def __init__(self, max_len: int):
        self.max_len = max_len
        self.length = 0

        self.k_buf = self.v_buf = None

    @property
    def k(self) -> torch.Tensor | None:
        if self.length == 0:
            return None
        return self.k_buf[:, :, :self.length, :]

    @property
    def v(self) -> torch.Tensor | None:
            if self.length == 0:
                return None
            return self.v_buf[:, :, :self.length, :]

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        n = k_new.shape[2]

        if self.length + n > self.max_len:
            raise ValueError("KV Cache Capacity has been Exceeded")

        if self.k_buf is None:
            shape = (*k_new.shape[:2], self.max_len, k_new.shape[3])

            self.k_buf = k_new.new_empty(shape)
            self.v_buf = v_new.new_empty(shape)

        self.k_buf[:, :, self.length : self.length + n] = k_new
        self.v_buf[:, :, self.length : self.length + n] = v_new

        self.length += n

        return self.k, self.v

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention: (B, S, d) -> (B, S, d). Output i sees inputs 0..i only unless attn_mask is given"

    Args: d_model, n_heads (d_model % n_heads == 0, else ValueError), dropout (applied to the
    attention weights and to the output projection, only in training mode).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model must be a multiple of n_heads")

        self.d_model = d_model
        self.n_heads = n_heads 
        self.d_head = d_model // n_heads

        self.dropout = dropout
        self.out_dropout = nn.Dropout(dropout)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None, attn_mask: torch.Tensor | None = None) -> torch.Tensor:

        if cache is not None and attn_mask is not None:
            raise ValueError("Dont need both kv-cache and attention mask")

        B, S, _ = x.shape

        qkv_out = self.qkv(x)
        q, k, v = qkv_out.chunk(3, dim=-1)

        q = q.reshape(B, S, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        k = k.reshape(B, S, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        v = v.reshape(B, S, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        
        if cache is None:
            is_causal = attn_mask is None
        else:
            is_causal = cache.k is None and attn_mask is None
            k, v = cache.append(k, v)

        attention = nn.functional.scaled_dot_product_attention(q, k, v, 
            attn_mask=attn_mask, is_causal=is_causal, dropout_p=self.dropout if self.training else 0.0)

        # Brings shape to (B, S, n_head, d_head)
        attention = attention.permute(0, 2, 1, 3)

        # Group back heads to (B, S, d_model)
        attention = attention.reshape(B, S, self.d_model)
        out = self.out_proj(attention)

        out = self.out_dropout(out)

        return out


class Block(nn.Module):
    """Pre-LN transformer block (GPT-2): x = x + attn(ln1(x)); x = x + mlp(ln2(x)).

    mlp = Linear(d, 4d) -> GELU -> Linear(4d, d) -> Dropout.

    Why pre-LN: the residual stream is never normalized, so gradients reach early layers through
    the identity path unchanged; post-LN (the original 2017 transformer) needs a careful LR warmup
    to train at all (Xiong et al. 2020, "On Layer Normalization in the Transformer Architecture").
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.attention = CausalSelfAttention(d_model, n_heads, dropout)

        # Map it into higher dimensional space so it has more capacity to learn non-linear transformations
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None, attn_mask: torch.Tensor | None = None) -> torch.Tensor:

        x = x + self.attention(self.ln1(x), cache=cache, attn_mask=attn_mask)
        x = x + self.mlp(self.ln2(x))
        
        return x


class TokenTransformerBase(nn.Module):
    """Embeddings, blocks and output head shared by the raster model (TokenTransformer, below) and the
    parallel model (parallel_transformer.py). They differ in the attention mask, in what forward reads and
    in what each output predicts, so each has its own forward.

    Args:
        codebook:   (K, D) frozen tokenizer codebook (`load_codebook`). In "learned" mode only K is used.
        d_model, n_layers, n_heads, dropout: the usual. Matched to the GRU (5.8M): 256, 7, 4.
        max_frames: the most frames forward may read, else ValueError. Sizes time_emb. The raster model reads
                    the frame it predicts too (8 context + 1 = 9); the parallel model reads only context (8).
        input_mode: how a frame token becomes a d_model vector:
                    "codebook": the frozen codebook row (a BUFFER `self.input_table`, a copy of
                                `codebook`) through a trainable Linear(D, d_model). Same input
                                information as the GRU (D31).
                    "learned":  a fresh nn.Embedding(K, d_model) (IRIS's choice; the ablation).
                    Anything else: ValueError.
        depth_labels: True adds `self.depth_emb` = nn.Embedding(MAX_DEPTH + 1, d_model): how many
                    generated steps deep each frame is (D50). Added to the 64 CELLS of a frame, not to
                    its action token (actions are always given, never generated).
                    Must be exactly ZERO after construction, so a fine-tuned model starts out identical to
                    the checkpoint it came from. False: no such parameter exists (old checkpoints).
    """

    def _init_weights(self, module: torch.nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def __init__(
        self,
        codebook: torch.Tensor,
        d_model: int = 256,
        n_layers: int = 7,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_frames: int = 9,
        input_mode: str = "codebook",
        num_actions: int = NUM_ACTIONS,
        depth_labels: bool = False,
    ):
        super().__init__()

        self.depth_labels = depth_labels
        if depth_labels:
            self.depth_emb = nn.Embedding(MAX_DEPTH + 1, d_model)

        K, D = codebook.shape

        if input_mode == "codebook":
            self.register_buffer(
                "input_table",
                codebook.detach().clone()
            )
            self.input_proj = nn.Linear(D, d_model)

        elif input_mode == "learned":
            self.input_table = nn.Embedding(K, d_model)
        else:
            raise ValueError(f"input_mode must be either codebook or learned, instead got {input_mode}")

        self.d_model = d_model
        self.input_mode = input_mode
        self.num_codes = K
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.max_frames = max_frames
        self.num_actions = num_actions

        self.action_emb = nn.Embedding(num_actions, d_model)
        self.cell_emb = nn.Embedding(TOKENS_PER_FRAME, d_model)
        self.time_emb = nn.Embedding(max_frames, d_model)

        self.dropout_layer = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, K)

        self.apply(self._init_weights)
        
        if depth_labels:
            nn.init.zeros_(self.depth_emb.weight)

    def _embed_sequence(
        self, frames: torch.Tensor, actions: torch.Tensor, append_last_frame: bool, depth: torch.Tensor | None = None
    ) -> torch.Tensor:

        B, F, H, W = frames.shape
        L = actions.shape[1] # num of actions/transitions

        flat_tokens = frames.reshape(B, F, H*W)
        
        if self.input_mode == "codebook":
            frame_emb = self.input_table[flat_tokens]
            frame_emb = self.input_proj(frame_emb)
        else:
            frame_emb = self.input_table(flat_tokens)

        if self.depth_labels:

            if depth is None:
                depth = torch.zeros((B, F), dtype=torch.long, device=frames.device)

            frame_emb = frame_emb + self.depth_emb(depth)[:, :, None, :]

        action_emb = self.action_emb(actions)

        # Broadcast to (B, L, 1, d_model) so we can interleave with frame_emb
        action_emb = action_emb[:, :, None, :]

        # We will add the last frame_emb after interleaving since there is one more frame than actions
        frames_with_actions = torch.cat([frame_emb[:, :L], action_emb], dim=2) 
        frames_with_actions = frames_with_actions.reshape(B, TOKENS_PER_FRAME * L, self.d_model)

        if append_last_frame:  
          frames_with_actions = torch.cat([frames_with_actions, frame_emb[:, L]], dim=1)

        # Add cell and time embeddings by position
        positions = torch.arange(TOKENS_PER_FRAME * L + (CELLS if append_last_frame else 0), device=frames.device)
        cell_pos = positions % TOKENS_PER_FRAME
        time_pos = positions // TOKENS_PER_FRAME

        # Get the full embedding
        z = frames_with_actions + self.cell_emb(cell_pos) + self.time_emb(time_pos)

        # Regularizes the input representations so it doesnt become overly dependent on particular embedding dims
        z = self.dropout_layer(z)

        return z


class TokenTransformer(TokenTransformerBase):
    """Causal transformer over [frame cells, action] sequences, predicting frame tokens in raster order
    (module docstring). Arguments: TokenTransformerBase."""

    def forward(self, tokens: torch.Tensor, actions: torch.Tensor, depth: torch.Tensor | None = None) -> torch.Tensor:
        """depth: (B, F) int64 labels in 0..MAX_DEPTH, one per frame, or None = every frame is true (label 0,
        whose embedding still counts). ValueError if labels are given to a model without depth_labels."""

        if depth is not None and not self.depth_labels:
            raise ValueError("Depth given but model was expecting no depth_labels")
            
        B, F, H, W = tokens.shape
        L = F - 1 # num of actions/transitions

        if F > self.max_frames:
            raise ValueError(f"Received {F} frames, but max_frames is {self.max_frames}")

        z = self._embed_sequence(tokens, actions, append_last_frame=True, depth=depth)

        # Pass the regularized embeddings through transformer
        for layer in self.blocks:
            z = layer(z)

        z = self.ln_f(z)
        logits = self.head(z)

        # Our transformer is predicting the "next" token so we dont want logits associated with frame 0
        logits = logits[:, CELLS:, :]
        logits = logits.reshape(B, L, TOKENS_PER_FRAME, self.num_codes)

        # Drop the action part in between each frame because we only care about cell predictions
        logits = logits[:, :, :-1, :]

        # Finally reshape into 8 x 8 grid for each frame
        logits = logits.reshape(B, L, GRID, GRID, self.num_codes)
        
        return logits
