"""Device selection and seeding, shared by every training script."""

from __future__ import annotations

import random

import numpy as np
import torch


def pick_device(name: str = "auto") -> torch.device:
    """`"auto"` picks cuda -> mps -> cpu (the project convention). Any other name is used as given."""

    if name == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")
        
        if torch.backends.mps.is_available():
            return torch.device("mps")
        
        return torch.device("cpu")

    return torch.device(name)


def seed_everything(seed: int) -> None:
    """Seed every random number generator a training run might use: Python's, NumPy's global one, torch's.

    Reproducibility rule for this project: a config plus a seed must reproduce a result.
    """

    # Note some GPU kernels are nondeterministic so same seed might only mean
    # statistically the same result
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
