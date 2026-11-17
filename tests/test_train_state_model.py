"""Spec for validate() in scripts/train_state_model.py.

The trick: a model that always predicts a zero delta rolls out to exactly the zero_motion
baseline, so we know in advance what every number validate() returns should be.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from worldmodel.data.episodes import collect_episode
from worldmodel.data.normalize import Normalizer
from worldmodel.env.physics import PhysicsConfig
from worldmodel.eval.horizon import horizon_curves, make_eval_windows, zero_motion
from worldmodel.models.state_dynamics import StateMLP

HORIZON, STRIDE = 20, 10

# scripts/ is not a package, so load the script as a module by its path.
_spec = importlib.util.spec_from_file_location(
    "train_state_model", Path(__file__).parents[1] / "scripts" / "train_state_model.py"
)
train_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_script)


class NoChange(nn.Module):
    """Always predicts 'nothing changes', i.e. a RAW delta of 0.

    Careful: that is NOT a normalized output of 0. denorm_delta(0) = delta_mean, a small drift.
    The normalized value that means 'no change' is norm_delta(0) = -delta_mean / delta_std.
    """

    def __init__(self, norm: Normalizer):
        super().__init__()
        self.norm = norm
        self.unused = nn.Parameter(torch.zeros(1))  # so .eval()/.train() behave like a real model

    def forward(self, s, a, h=None):
        return self.norm.norm_delta(torch.zeros_like(s)), None


@pytest.fixture(scope="module")
def val_data():
    eps = [collect_episode(seed=100 + i, num_steps=60) for i in range(3)]
    states = np.stack([e.states for e in eps]).astype(np.float32)  # (3, 61, 8)
    actions = np.stack([e.actions for e in eps]).astype(np.int64)  # (3, 60)
    cfg = PhysicsConfig()
    norm = Normalizer.fit(torch.from_numpy(states))

    s0, acts, true = make_eval_windows(states, actions, HORIZON, STRIDE)
    windows = (torch.from_numpy(s0), torch.from_numpy(acts), true)
    return states, actions, torch.from_numpy(states), torch.from_numpy(actions), norm, windows, cfg


def call_validate(model, val_data):
    _, _, vs, va, norm, windows, cfg = val_data
    if model == "no_change":
        model = NoChange(norm)
    return train_script.validate(model, norm, vs, va, windows, cfg)


def test_validate_returns_the_three_numbers_as_floats(val_data):
    out = call_validate("no_change", val_data)
    assert set(out) == {"val_loss", "val_agent_err", "val_ball_err"}
    for key, value in out.items():
        assert isinstance(value, float), f"{key} should be a plain float (use .item() / float())"


def test_validate_rollout_errors_are_the_last_step(val_data):
    """A no-change model IS zero_motion, so its errors must match zero_motion's at step H."""
    states, actions, *_, cfg = val_data
    s0, acts, true = make_eval_windows(states, actions, HORIZON, STRIDE)
    expected = horizon_curves(zero_motion(s0, acts), true, cfg)

    out = call_validate("no_change", val_data)
    assert out["val_agent_err"] == pytest.approx(expected["agent"]["all"][-1], rel=1e-5)
    assert out["val_ball_err"] == pytest.approx(expected["ball"]["all"][-1], rel=1e-5)


def test_validate_loss_is_teacher_forced_on_whole_episodes(val_data):
    """Predicting 'no change', the error per element is (0 - d) / delta_std, so the loss is
    mean((d / delta_std)^2) over every step of every val episode (not only the eval windows)."""
    _, _, vs, _, norm, _, _ = val_data
    expected = (((vs[:, 1:] - vs[:, :-1]) / norm.delta_std) ** 2).mean().item()

    out = call_validate("no_change", val_data)
    assert out["val_loss"] == pytest.approx(expected, rel=1e-5)


def test_validate_puts_the_model_in_eval_mode(val_data):
    model = StateMLP(hidden=16, num_layers=1)
    model.train()
    call_validate(model, val_data)
    assert not model.training, "call model.eval() at the start of validate()"
