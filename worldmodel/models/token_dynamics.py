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
    - Scale of the input. The trained codebook vectors have norm ~6.7 on real tokens, and the
      flattened input is far from zero-mean (per-dimension |mean| ~0.63 vs std ~0.34, because
      background codes dominate). Measured 2026-12-15 on 50 train episodes. A GRU's gates are
      sigmoids and tanhs: think about what a large, shifted input does to them at init. Options:
      a LayerNorm on the flattened input, or a Linear projection down to `hidden` first (which is
      your option (c) from the discussion, made explicit). Either is fine; say why you chose it.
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

        self.num_codes = K
        self.hidden = hidden
        self.num_layers = num_layers
        self.num_actions = num_actions
        self.input_mode = input_mode

        # LayerNorm -> Linear -> GRU
        # LayerNorm first recenters and rescales numbers in the frame's flattened vectors so GRU's gates are not over saturated
        # Linear layer just reduces parameters through a projection
        self.input_norm = nn.LayerNorm(GRID * GRID * D)
        self.input_proj = nn.Linear(GRID * GRID * D, hidden)
        self.gru = nn.GRU(
            hidden + num_actions,
            hidden,
            num_layers=num_layers,
            batch_first=True
        )

        self.head = nn.Linear(hidden, GRID * GRID * K)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L, 8, 8) int64 -> (B, L, 8, 8, D): each token replaced by its row of input_table."""
        return self.input_table[tokens]

    def forward_embedded(self, z: torch.Tensor, a: torch.Tensor, h=None) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, L, 8, 8, D) float, a (B, L) int64 -> logits (B, L, 8, 8, K), h."""

        B, L, _, _, D = z.shape

        z = z.reshape(B, L, GRID * GRID * D)
        x = self.input_proj(
            self.input_norm(z)
        )

        onehot_action = nn.functional.one_hot(a, num_classes=self.num_actions).float()
        x = torch.cat([x, onehot_action], dim=-1)

        output, h_n = self.gru(x, h)
        logits = self.head(output).reshape(B, L, GRID, GRID, self.num_codes)

        return logits, h_n

    def forward(self, tokens: torch.Tensor, a: torch.Tensor, h=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_embedded(self.embed(tokens), a, h)
