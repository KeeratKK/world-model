"""Token data for steps 5-6: frozen-tokenizer token grids per split, and the frozen codebook.

The token files come from `scripts/export_tokens.py` (D30):

    data/v1_tokens/<split>.npy   (E, T+1, 8, 8) uint16, episodes in the source manifest's order
    data/v1_tokens/manifest.json  tokenizer hash, shapes, per-split checks

`tokens[e, t]` is the frame in which `actions[e, t]` is taken (D10). Actions and states are not
duplicated in the token files: load them with `load_split_states(data_root, split)`, which uses the
same episode order, and call `check_aligned` on the pair.

Random training windows come from `sample_windows` in `transitions.py`: it indexes the first two
axes only, so it works unchanged on a (E, T+1, 8, 8) token tensor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_token_manifest(token_root: str | Path) -> dict:
    return json.loads((Path(token_root) / "manifest.json").read_text())


def load_split_tokens(token_root: str | Path, split: str, expected_sha256: str | None = None) -> np.ndarray:
    """Return a split's token grids as int64 (E, T+1, H, W).

    int64 because cross-entropy targets and embedding lookups want long indices (and PyTorch's
    uint16 support is limited). Train is ~100 MB as int64, so this is fine to keep on the device.

    Checks against the manifest: the split exists, the shape matches, every index is < num_codes,
    and, if `expected_sha256` is given, the tokens came from that tokenizer checkpoint (a prefix of
    the hash is enough). A mismatch raises ValueError instead of training on the wrong vocabulary.
    """

    manifest = load_token_manifest(token_root)
    tok = manifest["tokenizer"]

    if expected_sha256 is not None and not tok["sha256"].startswith(expected_sha256):
        raise ValueError(f"tokens in {token_root} come from tokenizer {tok['sha256'][:12]}…, "
                         f"expected {expected_sha256[:12]}…")
    if split not in manifest["splits"]:
        raise ValueError(f"split {split!r} not in {token_root}/manifest.json "
                         f"(have {sorted(manifest['splits'])})")

    info = manifest["splits"][split]
    arr = np.load(Path(token_root) / info["file"], allow_pickle=False)

    if list(arr.shape) != list(info["shape"]):
        raise ValueError(f"{split}: shape {arr.shape} does not match the manifest's {info['shape']}")
    if arr.size and int(arr.max()) >= tok["num_codes"]:
        raise ValueError(f"{split}: token {int(arr.max())} >= num_codes {tok['num_codes']}")

    return arr.astype(np.int64)


def check_aligned(tokens: np.ndarray | torch.Tensor, actions: np.ndarray | torch.Tensor) -> None:
    """Raise ValueError unless tokens (E, T+1, ...) and actions (E, T) describe the same episodes.

    This only catches shape mismatches (wrong split, wrong dataset length). Content alignment was
    verified once at export time (D30: re-encoded frames vs stored tokens, 0/64 mismatches).
    """

    E, T = actions.shape[:2]
    if tuple(tokens.shape[:2]) != (E, T + 1):
        raise ValueError(f"tokens {tuple(tokens.shape)} and actions {tuple(actions.shape)} are not "
                         f"aligned: expected tokens of shape ({E}, {T + 1}, ...)")


def load_codebook(tokenizer_path: str | Path) -> torch.Tensor:
    """The frozen tokenizer's codebook as a (num_codes, code_dim) float32 CPU tensor.

    Row k is the vector that token k stands for: the decoder's input for that cell.
    """

    ckpt = torch.load(Path(tokenizer_path), map_location="cpu", weights_only=False)
    return ckpt["model"]["quantizer.codebook.weight"].detach().clone().float()
