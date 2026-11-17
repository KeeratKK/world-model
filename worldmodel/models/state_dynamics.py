"""Step 3: dynamics models on the true state, s_{t+1} = f(s_t, a_t), plus autoregressive rollout.

Shared interface, so that one loss function and one rollout function serve both models:

    delta, h = model(s, a, h=None)
        s:     (B, L, 8)  NORMALIZED states, one per timestep
        a:     (B, L)     int64 actions in [0, NUM_ACTIONS)
        h:     the recurrent state from a previous call, or None to start fresh
        delta: (B, L, 8)  NORMALIZED predicted change, one per timestep
        h:     the recurrent state after the last timestep (always None for the MLP)

The output at timestep t may depend only on inputs at times <= t (causality). For the MLP it depends
on time t alone; the GRU also sees t-1, t-2, ... through its hidden state.

Why predict a delta: s_{t+1} is mostly a copy of s_t, so predicting it directly wastes capacity on
learning the identity, and errors in the large position values would swamp the small velocity ones.
Predicting the change (a residual) is the same idea as a ResNet skip connection.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel.data.normalize import Normalizer
from worldmodel.env.physics import NUM_ACTIONS

STATE_DIM = 8


class StateMLP(nn.Module):
    """Feed-forward model: [s_t, onehot(a_t)] -> delta_t, applied to every timestep independently.

    `num_layers` hidden layers of width `hidden`, then a linear output layer of size STATE_DIM.
    """

    def __init__(self, hidden: int = 256, num_layers: int = 3, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.num_actions = num_actions

        layers = []
        layer_size = STATE_DIM + num_actions

        for _ in range(num_layers):
            layers += [nn.Linear(layer_size, hidden), nn.ReLU()]
            layer_size = hidden

        layers.append(nn.Linear(hidden, STATE_DIM))
        self.model = nn.Sequential(*layers)

    def forward(self, s: torch.Tensor, a: torch.Tensor, h=None):

        a_onehot = torch.nn.functional.one_hot(a, num_classes=self.num_actions).float()
        x = torch.cat((s, a_onehot), dim=-1)
        delta = self.model(x)

        return delta, None


class StateGRU(nn.Module):
    """Recurrent model: a GRU over [s_t, onehot(a_t)], then a linear head from the hidden state to delta_t."""

    def __init__(self, hidden: int = 256, num_layers: int = 1, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.num_actions = num_actions

        self.gru = nn.GRU(
            input_size = STATE_DIM + num_actions,
            hidden_size = hidden,
            num_layers = num_layers,
            batch_first = True
        )

        self.head = nn.Linear(hidden, STATE_DIM)

    def forward(self, s: torch.Tensor, a: torch.Tensor, h=None):

        a_onehot = torch.nn.functional.one_hot(a, num_classes=self.num_actions).float()
        x = torch.cat((s, a_onehot), dim=-1)

        output, h_n = self.gru(x, h)
        delta = self.head(output)

        return delta, h_n
        

@torch.no_grad()
def rollout(model: nn.Module, norm: Normalizer, s0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Imagine H steps ahead from a true starting state, feeding the model its own predictions.

    s0:      (B, 8)  RAW starting states
    actions: (B, H)  the actions to take, actions[:, k] applied at step k
    returns: (B, H+1, 8) RAW states; [:, 0] is s0, [:, k+1] is the prediction after actions[:, k]

    This is the core of every world model in the project (same thing with frame
    tokens): after the first step, the model never sees a true state again. Any error it makes
    becomes part of its next input, which is why errors grow with the horizon.
    """

    B, H = actions.shape
    pred_states = [s0]

    cur_state = s0
    prev_h = None
    for k in range(H):
        norm_states = norm.norm_state(cur_state)
        delta, new_h = model(norm_states[:, None, :], actions[:, k:k+1], prev_h)
        denorm_delta = norm.denorm_delta(delta)

        # Dont use += since it will just overwrite s0 and final pred_states will just be final state
        cur_state = cur_state + denorm_delta[:, 0]
        prev_h = new_h
        pred_states.append(cur_state)

    return torch.stack(pred_states, dim=1)


def build_model(kind: str, hidden: int, num_layers: int) -> nn.Module:
    if kind == "mlp":
        return StateMLP(hidden=hidden, num_layers=num_layers)
    if kind == "gru":
        return StateGRU(hidden=hidden, num_layers=num_layers)
    raise ValueError(f"unknown model kind {kind!r} (expected 'mlp' or 'gru')")
