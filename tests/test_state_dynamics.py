"""Spec for worldmodel/models/state_dynamics.py and worldmodel/training/state_losses.py.

Fails until you implement them. The rollout and loss tests use small fake models whose outputs are
known exactly, so they check YOUR rollout/loss logic independently of the real networks.
"""

import pytest
import torch
from torch import nn

from worldmodel.data.normalize import Normalizer
from worldmodel.models.state_dynamics import STATE_DIM, StateGRU, StateMLP, build_model, rollout
from worldmodel.training.state_losses import loss_fn, train_step

B, L = 4, 6


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, L, STATE_DIM, generator=g), torch.randint(5, (B, L), generator=g)


def identity_norm():
    z, o = torch.zeros(STATE_DIM), torch.ones(STATE_DIM)
    return Normalizer(z, o, z.clone(), o.clone())


def skewed_norm():
    """State and delta stats that differ from each other and from identity, to catch mixed-up transforms."""
    r = torch.arange(STATE_DIM, dtype=torch.float32)
    return Normalizer(30 + r, 10 + r, 0.1 * (r - 4), 0.5 + 0.1 * r)


# ---- models -------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [StateMLP, StateGRU])
def test_output_shape(cls):
    s, a = batch()
    delta, _ = cls(hidden=32, num_layers=2)(s, a)
    assert delta.shape == (B, L, STATE_DIM)


def test_mlp_returns_no_hidden_state():
    s, a = batch()
    _, h = StateMLP(hidden=32)(s, a)
    assert h is None


def test_mlp_layer_count():
    """num_layers hidden layers plus one output layer."""
    m = StateMLP(hidden=32, num_layers=3)
    assert sum(isinstance(x, nn.Linear) for x in m.modules()) == 4


def test_gru_hidden_state_shape():
    s, a = batch()
    _, h = StateGRU(hidden=32, num_layers=2)(s, a)
    assert h.shape == (2, B, 32)


@pytest.mark.parametrize("cls", [StateMLP, StateGRU])
def test_actions_change_the_prediction(cls):
    torch.manual_seed(0)
    model = cls(hidden=32)
    s, a = batch()
    d1, _ = model(s, a)
    d2, _ = model(s, (a + 1) % 5)
    assert not torch.allclose(d1, d2), "the model ignores its action input"


def test_mlp_is_independent_across_time():
    torch.manual_seed(0)
    model = StateMLP(hidden=32)
    s, a = batch()
    d1, _ = model(s, a)
    s2 = s.clone()
    s2[:, 2] += 1.0
    d2, _ = model(s2, a)
    changed = ~torch.isclose(d1, d2).all(dim=-1).all(dim=0)  # (L,): which timesteps changed
    assert changed.tolist() == [t == 2 for t in range(L)]


def test_gru_is_causal():
    """Changing the input at t=3 may change outputs at t>=3 but never before."""
    torch.manual_seed(0)
    model = StateGRU(hidden=32)
    s, a = batch()
    d1, _ = model(s, a)
    s2 = s.clone()
    s2[:, 3] += 1.0
    d2, _ = model(s2, a)
    torch.testing.assert_close(d1[:, :3], d2[:, :3])
    assert not torch.allclose(d1[:, 3], d2[:, 3])


def test_gru_hidden_state_continues_a_sequence():
    """Running 6 steps at once == running 3, then 3 more starting from the returned h."""
    torch.manual_seed(0)
    model = StateGRU(hidden=32, num_layers=2)
    s, a = batch()
    full, _ = model(s, a)
    first, h = model(s[:, :3], a[:, :3])
    second, _ = model(s[:, 3:], a[:, 3:], h)
    torch.testing.assert_close(torch.cat([first, second], dim=1), full, atol=1e-5, rtol=1e-5)


def test_build_model():
    assert isinstance(build_model("mlp", 32, 2), StateMLP)
    assert isinstance(build_model("gru", 32, 1), StateGRU)


# ---- rollout (fake models with known outputs) ---------------------------------------------------


class ConstantDelta(nn.Module):
    """Always predicts the same normalized delta; also checks it is called one step at a time."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, s, a, h=None):
        assert s.shape[1] == 1 and a.shape[1] == 1, "rollout must call the model one timestep at a time"
        return torch.full_like(s, self.value), None


class GrowWithInput(nn.Module):
    """Predicts delta = 0.1 * (normalized input state), so the rollout must feed back its own predictions."""

    def forward(self, s, a, h=None):
        return 0.1 * s, None


class CountCalls(nn.Module):
    """Uses h as a call counter: delta = (number of calls so far) * ones. Checks h is passed back in."""

    def forward(self, s, a, h=None):
        h = 1 if h is None else h + 1
        return torch.full_like(s, float(h)), h


def test_rollout_shape_and_first_state():
    s0 = torch.randn(B, STATE_DIM)
    out = rollout(ConstantDelta(0.0), identity_norm(), s0, torch.zeros(B, 5, dtype=torch.long))
    assert out.shape == (B, 6, STATE_DIM)
    torch.testing.assert_close(out[:, 0], s0)


def test_rollout_denormalizes_the_delta():
    """A zero normalized delta means a raw step of exactly delta_mean, every step."""
    norm, s0, H = skewed_norm(), torch.randn(B, STATE_DIM), 5
    out = rollout(ConstantDelta(0.0), norm, s0, torch.zeros(B, H, dtype=torch.long))
    k = torch.arange(H + 1, dtype=torch.float32)[None, :, None]
    torch.testing.assert_close(out, s0[:, None] + k * norm.delta_mean)


def test_rollout_feeds_back_its_own_predictions():
    """With identity stats and delta = 0.1 * s, each step multiplies the state by 1.1."""
    s0, H = torch.randn(B, STATE_DIM), 4
    out = rollout(GrowWithInput(), identity_norm(), s0, torch.zeros(B, H, dtype=torch.long))
    expected = torch.stack([s0 * 1.1**k for k in range(H + 1)], dim=1)
    torch.testing.assert_close(out, expected)


def test_rollout_normalizes_the_input_state():
    """Same as above with skewed stats: the model must see norm_state(s), not s."""
    norm, s0, H = skewed_norm(), torch.randn(B, STATE_DIM) + 30, 3
    out = rollout(GrowWithInput(), norm, s0, torch.zeros(B, H, dtype=torch.long))
    s, expected = s0, [s0]
    for _ in range(H):
        s = s + norm.denorm_delta(0.1 * norm.norm_state(s))
        expected.append(s)
    torch.testing.assert_close(out, torch.stack(expected, dim=1))


def test_rollout_carries_the_recurrent_state():
    """Deltas 1, 2, 3, ... (identity stats), so after k steps the state has grown by k(k+1)/2."""
    s0, H = torch.zeros(B, STATE_DIM), 5
    out = rollout(CountCalls(), identity_norm(), s0, torch.zeros(B, H, dtype=torch.long))
    k = torch.arange(H + 1, dtype=torch.float32)
    torch.testing.assert_close(out[0, :, 0], k * (k + 1) / 2)


@pytest.mark.parametrize("cls", [StateMLP, StateGRU])
def test_rollout_runs_the_real_models(cls):
    out = rollout(cls(hidden=16), identity_norm(), torch.randn(B, STATE_DIM), torch.randint(5, (B, 7)))
    assert out.shape == (B, 8, STATE_DIM) and torch.isfinite(out).all()


# ---- loss and train step ------------------------------------------------------------------------


class Oracle(nn.Module):
    """Checks that it receives the normalized first-L states, then returns the exact normalized target."""

    def __init__(self, norm, states, actions):
        super().__init__()
        self.norm, self.states, self.actions = norm, states, actions

    def forward(self, s, a, h=None):
        torch.testing.assert_close(s, self.norm.norm_state(self.states[:, :-1]), msg="wrong model input")
        torch.testing.assert_close(a, self.actions, msg="wrong actions passed to the model")
        return self.norm.norm_delta(self.states[:, 1:] - self.states[:, :-1]), None


class Zeros(nn.Module):
    def forward(self, s, a, h=None):
        return torch.zeros_like(s), None


def window_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    states = 30 + torch.randn(B, L + 1, STATE_DIM, generator=g).cumsum(dim=1)
    return states, torch.randint(5, (B, L), generator=g)


def test_loss_is_zero_for_a_perfect_prediction():
    norm = skewed_norm()
    states, actions = window_batch()
    loss = loss_fn(Oracle(norm, states, actions), norm, states, actions)
    assert loss.ndim == 0 and loss.item() == pytest.approx(0.0, abs=1e-10)


def test_loss_is_mse_in_normalized_delta_units():
    norm = skewed_norm()
    states, actions = window_batch()
    target = norm.norm_delta(states[:, 1:] - states[:, :-1])
    loss = loss_fn(Zeros(), norm, states, actions)
    assert loss.item() == pytest.approx((target**2).mean().item(), rel=1e-5)


@pytest.mark.parametrize("cls", [StateMLP, StateGRU])
def test_train_step_overfits_a_fixed_batch(cls):
    """A model that can't memorize one small batch has a bug in the model, the loss or the update."""
    torch.manual_seed(0)
    states, actions = window_batch()
    norm = Normalizer.fit(states)
    model = cls(hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = train_step(model, opt, norm, states, actions)
    assert isinstance(first, float)
    for _ in range(300):
        last = train_step(model, opt, norm, states, actions)
    assert last < 0.05 * first
