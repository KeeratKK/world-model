"""Spec for worldmodel/config.py and worldmodel/training/device.py. Fails until you implement them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from worldmodel.config import load_config, save_config
from worldmodel.training.device import pick_device, seed_everything


@dataclass
class Cfg:
    name: str = "run"
    lr: float = 1e-3
    steps: int = 100
    flag: bool = False


def write(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return path


def test_defaults_without_file():
    assert load_config(Cfg) == Cfg()


def test_file_sets_values_and_missing_keys_keep_defaults(tmp_path):
    cfg = load_config(Cfg, write(tmp_path, "name: big\nsteps: 500\n"))
    assert cfg == Cfg(name="big", steps=500)


def test_empty_file_gives_defaults(tmp_path):
    assert load_config(Cfg, write(tmp_path, "")) == Cfg()


def test_overrides_beat_the_file(tmp_path):
    cfg = load_config(Cfg, write(tmp_path, "steps: 500\nname: big\n"), ["steps=7", "flag=true"])
    assert cfg == Cfg(name="big", steps=7, flag=True)


def test_overrides_without_a_file():
    assert load_config(Cfg, None, ["name=gru"]).name == "gru"


def test_yaml_1_1_float_gotcha(tmp_path):
    """PyYAML reads `1e-3` as a string; a float field must still end up as the float 0.001."""
    cfg = load_config(Cfg, write(tmp_path, "lr: 1e-3\n"))
    assert isinstance(cfg.lr, float) and cfg.lr == pytest.approx(1e-3)
    cfg = load_config(Cfg, None, ["lr=3e-4"])
    assert isinstance(cfg.lr, float) and cfg.lr == pytest.approx(3e-4)


def test_int_is_accepted_for_a_float_field(tmp_path):
    cfg = load_config(Cfg, write(tmp_path, "lr: 1\n"))
    assert isinstance(cfg.lr, float) and cfg.lr == 1.0


def test_unknown_key_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="lr_rate"):
        load_config(Cfg, write(tmp_path, "lr_rate: 0.1\n"))
    with pytest.raises(ValueError):
        load_config(Cfg, None, ["stpes=5"])


def test_override_without_equals_fails():
    with pytest.raises(ValueError):
        load_config(Cfg, None, ["steps"])


def test_wrong_types_fail(tmp_path):
    with pytest.raises((TypeError, ValueError)):
        load_config(Cfg, write(tmp_path, "steps: ten\n"))
    with pytest.raises(TypeError):
        load_config(Cfg, write(tmp_path, "steps: true\n"))  # bool is a subclass of int; still reject it
    with pytest.raises(TypeError):
        load_config(Cfg, write(tmp_path, "flag: 3\n"))


def test_save_then_load_roundtrip(tmp_path):
    cfg = Cfg(name="x", lr=2.5e-4, steps=3, flag=True)
    path = tmp_path / "sub" / "config.yaml"  # parent directory doesn't exist yet
    save_config(cfg, path)
    assert load_config(Cfg, path) == cfg


def test_pick_device():
    assert pick_device("cpu") == torch.device("cpu")
    assert pick_device().type in {"cuda", "mps", "cpu"}
    if torch.backends.mps.is_available() and not torch.cuda.is_available():
        assert pick_device().type == "mps"


def test_seed_everything_makes_all_rngs_repeat():
    import random

    seed_everything(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item(), torch.nn.Linear(3, 3).weight.sum().item())
    seed_everything(123)
    b = (random.random(), np.random.rand(), torch.rand(1).item(), torch.nn.Linear(3, 3).weight.sum().item())
    assert a == b
