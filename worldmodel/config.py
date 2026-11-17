"""Experiment configs: a dataclass is the schema, a YAML file holds one experiment's values.

- The dataclass names every field, with its type and default. Editors can complete and check it,
  and a misspelled key fails loudly instead of being silently ignored.
- A YAML file (`configs/*.yaml`) sets the values for one experiment variant. Fields it leaves out
  keep the dataclass default.
- Command-line `key=value` overrides beat the file, for quick one-off changes.

Precedence, lowest to highest: dataclass defaults < YAML file < command-line overrides.

This is the same pattern as Hydra's "structured configs", written by hand to keep it small.
Configs are flat (no nesting), which is enough for this project.
"""

from __future__ import annotations

import dataclasses
import typing
from pathlib import Path
from typing import TypeVar

import yaml

T = TypeVar("T")


def _coerce(key: str, value, typ):
    """Convert one parsed YAML value to the field's declared type `typ` (int, float, bool or str).

    - A float field accepts an int (`steps: 3` -> 3.0) and a numeric string (see the gotcha below).
    - An int field accepts a numeric string.
    - Anything else of the wrong type raises TypeError, naming the key.

    The gotcha: PyYAML implements YAML 1.1, which reads `1e-3` as the STRING "1e-3" (it only
    recognizes `1.0e-3` as a float). Learning rates are usually written as 1e-3, so a float field
    has to accept a numeric string.
    """
    
    if isinstance(value, bool) and typ != bool:
        raise TypeError(f"Config field {key!r} expects {typ.__name__}, got {value!r} ({type(value).__name__})")
    if typ == float and isinstance(value, (int, str)):
        return float(value)
    if typ == int and isinstance(value, str):
        return int(value)
    if isinstance(value, typ):
        return value

    raise TypeError(f"Config field {key!r} expects {typ.__name__}, got {value!r} ({type(value).__name__})")


def load_config(cls: type[T], path: str | Path | None = None, overrides: list[str] = ()) -> T:
    """Build an instance of the dataclass `cls` from its defaults, then the YAML at `path`, then overrides.

    overrides: strings like "lr=3e-4" or "model=gru". Parse each value with yaml.safe_load, so
    "3" becomes an int, "true" a bool and "gru" a string, then coerce it like the file's values.
    Raise ValueError for an override without "=", and for any key that isn't a field of `cls`.
    """

    hints = typing.get_type_hints(cls)
    values = {}

    if path is not None:
        with Path(path).open("r", encoding="utf-8") as file:
            values = yaml.safe_load(file) or {}

    for override in overrides:
        key, sep, raw_val = override.partition("=")

        if not sep:
            raise ValueError(f"Invalid override {override!r}: expected 'key=value'")

        values[key] = yaml.safe_load(raw_val)

    for field, val in values.items():
        if field not in hints:
            raise ValueError(
                f"Invalid: key {field!r} is not a field of {cls.__name__}. "
                f"Valid fields: {sorted(hints)}"
            )

        values[field] = _coerce(field, val, hints[field])

    return cls(**values)


def save_config(cfg, path: str | Path) -> None:
    """Write the fully resolved config as YAML, so every run records exactly what it used."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(dataclasses.asdict(cfg), file, sort_keys=False)
