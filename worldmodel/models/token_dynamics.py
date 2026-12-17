"""Step 5: a GRU dynamics model over frozen-tokenizer token grids (the baseline for step 6, D3).

Interface (the token version of D16's `delta, h = model(s, a, h)`):

    logits, h = model(tokens, a, h=None)
        tokens: (B, L, 8, 8)       int64 token ids of frames t = 0..L-1
        a:      (B, L)             int64 actions; a[:, t] is taken in frame t
        h:      the recurrent state from a previous call, or None to start fresh
        logits: (B, L, 8, 8, K)    unnormalized scores over the K codes for every cell of
                                   frame t+1, given frames <= t and actions <= t
        h:      the recurrent state after the last timestep

Design (agreed 2026-12-15, step 5 discussion):
- Output: one distribution over the K codes per cell, trained with cross-entropy, so the GRU and
  the step 6 transformer predict the same thing with the same loss. The 64 cells of a frame are
  predicted in parallel from one hidden state, so they are conditionally independent given h
  (the transformer will not have this limitation).
- Input: each token is looked up in a (K, D) input table and the 64 vectors are flattened. The
  flatten keeps position: each cell gets its own columns in the first linear map, so "code 17 at
  the top left" and "code 17 at the bottom right" can mean different things.
    input_mode="codebook": the table is the FROZEN tokenizer codebook (default)
    input_mode="learned":  a fresh trainable nn.Embedding(K, D) (the ablation)
- Two entry points, so rollouts can feed back either real tokens or vectors:
    embed(tokens) -> vectors (B, L, 8, 8, D)       table lookup only
    forward_embedded(z, a, h) -> logits, h          everything after the lookup
    forward(tokens, a, h) = forward_embedded(embed(tokens), a, h)
  The straight-through feedback (stage 3) builds z from probabilities, `probs @ input_table`,
  and calls forward_embedded, so that path must not assume z came from a lookup.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.env.physics import NUM_ACTIONS

GRID = 8


class TokenGRU(nn.Module):
    """[flatten(embed(tokens_t)), onehot(a_t)] -> GRU -> per-cell logits over K codes for frame t+1.

    Args:
        codebook:   (K, D) the frozen tokenizer codebook (`load_codebook`). Always required: in
                    "learned" mode only its shape is used (K and D for the fresh table).
        hidden:     GRU hidden size.
        num_layers: GRU layers.
        input_mode: "codebook" (frozen table) or "learned" (fresh trainable table).
        head:       "full" (default): Linear(hidden, 64*K), separate weights for every (cell, code).
                    "factorized": Linear(hidden, 64*head_dim) gives each cell its own head_dim
                    features, then ONE Linear(head_dim, K), shared by all 64 cells, maps features
                    to code logits. Both Linears have biases.
        head_dim:   features per cell for the factorized head (m).
        head_act:   "none" or "relu", applied to the per-cell features of the factorized head
                    (between the two Linears). Only "none" is valid with head="full".

    Head (added 2026-12-15; runs/token_gru memorized: train chg 0.79 vs val 0.27, and the full head
    is 16.8M of 20.5M parameters):
    - `head_logits(out)`: GRU outputs (B, L, hidden) -> logits (B, L, 8, 8, K). forward_embedded
      must use it, so the head can be tested on its own.
    - The factorized head with head_act="none" is still affine in `out` (a rank-m version of the
      full head); with "relu" it is not.
    - Unknown head / head_act values, or head="full" with head_act="relu", raise ValueError.

    Requirements (tests/test_token_dynamics.py):
    - `self.input_table` is the (K, D) tensor `embed` looks rows up in.
      "codebook": a BUFFER (register_buffer), equal to `codebook`. Not a parameter: the optimizer
      must never see it, but it must be saved in the state_dict and move with `.to(device)`.
      Store a copy, so the caller's tensor is never aliased.
      "learned": a PARAMETER of the same shape (e.g. an nn.Embedding's weight), freshly initialized.
    - `self.num_codes` (K), `self.hidden`, `self.num_layers`.
    - Causal: logits at t depend only on inputs at times <= t.
    - Stateful: running L steps in one call equals running them in chunks, passing h along.
    - `forward_embedded` must let gradients reach `z` (needed for straight-through feedback).

    Hints:
    - Scale of the input: see `fit_input_stats`. (The original hint here suggested LayerNorm; that
      was wrong, it collapsed the model. See the note above `fit_input_stats`.)
    - The head maps hidden -> 8*8*K numbers; reshape to (B, L, 8, 8, K). With K = 512 that is
      32,768 outputs per step: the head is most of the parameter count. That is expected.
    - Reuse StateGRU's pattern (worldmodel/models/state_dynamics.py): one-hot actions, batch_first.
    """

    def __init__(
        self,
        codebook: torch.Tensor,
        hidden: int = 512,
        num_layers: int = 1,
        input_mode: str = "codebook",
        num_actions: int = NUM_ACTIONS,
        head: str = "full",
        head_dim: int = 64,
        head_act: str = "none",
    ):
        super().__init__()

        K, D = codebook.shape

        if input_mode == "codebook":
            self.register_buffer(
                "input_table",
                codebook.detach().clone()
            )
        elif input_mode == "learned":
            self.input_table = nn.Parameter(torch.randn(K, D))
        else:
            raise ValueError(f"input_mode must be either codebook or learned, instead got {input_mode}")

        if head not in ("full", "factorized"):
            raise ValueError(f"head must be 'full' or 'factorized', got {head!r}")
        if head_act not in ("none", "relu"):
            raise ValueError(f"head_act must be 'none' or 'relu', got {head_act!r}")
        if head == "full" and head_act != "none":
            raise ValueError("head_act='relu' is only possible when head='factorized'")

        self.num_codes = K
        self.hidden = hidden
        self.num_layers = num_layers
        self.num_actions = num_actions
        self.input_mode = input_mode

        # center (fixed train stats) -> Linear -> GRU
        # Centering removes the part of the input that is the same in every frame (the background) which
        # otherwise acts like a huge bias that Adam grows until the GRU's gates saturate
        self.register_buffer("input_mean", torch.zeros(GRID * GRID * D))
        self.register_buffer("input_scale", torch.ones(()))
        self.input_proj = nn.Linear(GRID * GRID * D, hidden)
        self.gru = nn.GRU(
            hidden + num_actions,
            hidden,
            num_layers=num_layers,
            batch_first=True
        )

        self.head_type = head
        self.head_dim = head_dim
        self.head_act = head_act

        if head == "full":
            self.head = nn.Linear(hidden, GRID * GRID * K)
        else:
            self.head_cells = nn.Linear(hidden, GRID * GRID * head_dim)
            self.head_out = nn.Linear(head_dim, K)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L, 8, 8) int64 -> (B, L, 8, 8, D): each token replaced by its row of input_table."""
        return self.input_table[tokens]

    @torch.no_grad()
    def fit_input_stats(self, tokens: torch.Tensor, max_frames: int = 20000, seed: int = 0) -> None:
        """Set input_mean (per dimension) and input_scale (one number) from TRAIN token grids.

        tokens: (..., 8, 8) int64, e.g. the whole train split (E, T+1, 8, 8). A seeded random sample
                of `max_frames` frames is enough (the mean of 4096 numbers over 20k frames is stable)
                and keeps memory small (20k x 4096 floats = 330 MB).

        In "learned" mode the table keeps changing during training, so stats fitted at the start go
        stale. Fine as a starting point; revisit when the ablation runs.
        """

        frames = tokens.reshape(-1, GRID, GRID)
        n = min(max_frames, frames.shape[0])

        idx = torch.randperm(frames.shape[0], generator=torch.Generator().manual_seed(seed))[:n]
        z = self.embed(frames[idx.to(frames.device)]).reshape(n, -1).float()  # (n, 4096)
        mean = z.mean(dim=0)

        self.input_mean.copy_(mean)
        self.input_scale.copy_((z - mean).std())

    def head_logits(self, out: torch.Tensor) -> torch.Tensor:
        B, L, _ = out.shape

        if self.head_type == "full":
            return self.head(out).reshape(B, L, GRID, GRID, self.num_codes)

        output = self.head_cells(out).reshape(B, L, GRID, GRID, self.head_dim)

        if self.head_act == "relu":
            output = nn.functional.relu(output)

        return self.head_out(output)

    def forward_embedded(self, z: torch.Tensor, a: torch.Tensor, h=None) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, L, 8, 8, D) float, a (B, L) int64 -> logits (B, L, 8, 8, K), h."""

        B, L, _, _, D = z.shape

        z = z.reshape(B, L, GRID * GRID * D)
        x = self.input_proj(
            (z - self.input_mean) / self.input_scale
        )

        onehot_action = nn.functional.one_hot(a, num_classes=self.num_actions).float()
        x = torch.cat([x, onehot_action], dim=-1)

        output, h_n = self.gru(x, h)
        logits = self.head_logits(output)

        return logits, h_n

    def forward(self, tokens: torch.Tensor, a: torch.Tensor, h=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_embedded(self.embed(tokens), a, h)


@torch.no_grad()
def imagine(model: nn.Module, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Burn in on C true frames, then predict H frames, feeding each argmax prediction back in.

    context: (B, C, 8, 8) int64  TRUE tokens of C consecutive frames; the last one, context[:, -1],
                                 is "now" (the s0 of the D18 windows)
    actions: (B, C-1+H) int64    actions[:, j] is taken in sequence frame j (j = 0 is context[:, 0]).
                                 The first C-1 are the transitions inside the context; actions[:, C-1]
                                 is taken in context[:, -1] and produces the first prediction.
    returns: (B, H, 8, 8) int64  predicted tokens of frames 1..H after context[:, -1]

    This is the token version of `state_dynamics.rollout`, and D16's interface makes it the same
    loop: `logits, h = model(tokens, a, h)`.

    Burn-in (C = 8, agreed 2026-12-16): one frame carries no velocity, and coarse tokens hide
    sub-cell motion, so the model needs several frames before its predictions are any good
    (val changed-cell accuracy: 0.15 after 1 frame, 0.46 after 2, ~0.60 from 6 on). During the
    burn-in the model only reads; nothing it predicts there is used.

    Feedback (stage 2 of the agreed plan): after the burn-in, each step's input is the argmax of the
    previous step's logits, never a true frame. Keep the recurrent state h from one call to the
    next instead of re-reading the whole history: same result for a GRU, and O(H) not O(H^2).
    """

    B, C, _, _ = context.shape
    _, size = actions.shape

    H = size - C + 1
    logits, h = model(context, actions[:, :C])

    predictions = []
    tokens = logits[:, -1].argmax(dim=-1)[:, None]
    predictions.append(tokens)

    for t in range(H - 1):
        logits, h = model(tokens, actions[:, C+t:C+t+1], h)
        tokens = logits[:, -1].argmax(dim=-1)[:, None]
        predictions.append(tokens)

    return torch.cat(predictions, dim=1)
