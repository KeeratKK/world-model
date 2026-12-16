"""Step 4, last task: freeze the tokenizer and export every split as token grids (D6, D21).

Usage:
    python scripts/export_tokens.py
    python scripts/export_tokens.py --source runs/vqvae_restart --frozen runs/tokenizer_v1 --out data/v1_tokens

1. Freeze: copy <source>/model.pt to <frozen>/model.pt, make it read-only, and record its SHA-256.
   If <frozen>/model.pt already exists, it must have the same hash; this script never overwrites
   a frozen tokenizer with a different one (start a tokenizer_v2 instead).
2. Export: encode every frame of every split. <out>/<split>.npy holds tokens (E, T+1, 8, 8)
   uint16 (512 codes don't fit in uint8), episodes in manifest order: tokens[e, t] is the frame
   in which actions[e, t] is taken, the same alignment as states (D10). Actions and states are
   not copied: load them with load_split_states(data, split) as before.
3. Verify, per split (results go into the manifest):
   - determinism: the first chunk encoded a second time gives identical tokens
   - device agreement: the share of tokens that match when encoded on the CPU instead (argmin
     ties between near-equidistant codes can differ across devices; recorded, not enforced)
   - alignment: random (episode, t) pairs re-encoded from the episode .npz files directly,
     bypassing load_split_frames, must equal the stored tokens
   - round trip: decode a fixed subset of the stored tokens and score it against the real frames
     with object_metrics: should match the check 1 numbers (val: IoU ~0.96, ~0.12 px)
4. Write <out>/manifest.json and <frozen>/manifest.json.

Memory: frames are loaded `--episodes-per-chunk` episodes at a time (default 1000, ~2.5 GB of
uint8), never a whole split, so a 10x train split (~25 GB of frames) exports on a 24 GB machine.
The checks run on a fixed random subset of at most `VERIFY_EPISODES` episodes per split.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.episodes import load_manifest, split_paths
from worldmodel.data.frames import frames_to_float
from worldmodel.eval.codebook import code_usage
from worldmodel.eval.recon import object_metrics
from worldmodel.models.autoencoder import to_image
from worldmodel.training.device import pick_device

import importlib.util

_spec = importlib.util.spec_from_file_location("inspect_recon", Path(__file__).parent / "inspect_recon.py")
_inspect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inspect)
load_model = _inspect.load_model

VERIFY_SEED = 0
ROUND_TRIP_FRAMES = 4000
ALIGNMENT_SAMPLES = 64
DEVICE_CHECK_FRAMES = 2000
VERIFY_EPISODES = 1000


def load_frames(paths: list[Path]) -> np.ndarray:
    """uint8 (len(paths) * (T+1), 3, 64, 64), episode-major: load_split_frames for a list of files."""
    out = None
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            f = z["frames"].transpose(0, 3, 1, 2)
        if out is None:
            out = np.empty((len(paths) * len(f), *f.shape[1:]), dtype=np.uint8)
        out[i * len(f) : (i + 1) * len(f)] = f
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def freeze(source: Path, frozen: Path) -> str:
    src, dst = source / "model.pt", frozen / "model.pt"
    src_hash = sha256(src)
    if dst.exists():
        dst_hash = sha256(dst)
        if dst_hash != src_hash:
            raise SystemExit(f"{dst} exists with a different hash ({dst_hash[:12]} vs {src_hash[:12]}). "
                             "A frozen tokenizer is never overwritten: choose a new --frozen directory.")
        print(f"already frozen: {dst} ({src_hash[:12]})")
        return src_hash
    frozen.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only
    shutil.copy2(source / "config.yaml", frozen / "config.yaml")
    assert sha256(dst) == src_hash
    print(f"froze {src} -> {dst} ({src_hash[:12]})")
    return src_hash


@torch.no_grad()
def encode_all(model, frames_u8: torch.Tensor, chunk: int) -> torch.Tensor:
    return torch.cat([model.encode_indices(frames_to_float(frames_u8[i : i + chunk])).cpu()
                      for i in range(0, len(frames_u8), chunk)])


@torch.no_grad()
def verify(model, cpu_model, paths: list[Path], frames: torch.Tensor, tokens: np.ndarray, chunk: int) -> dict:
    """paths, frames and tokens all describe the same episodes, in the same order (a subset of a split)."""
    E, T1 = tokens.shape[:2]
    flat = torch.from_numpy(tokens.reshape(-1, 8, 8).astype(np.int64))
    rng = np.random.default_rng(VERIFY_SEED)

    first = model.encode_indices(frames_to_float(frames[:chunk])).cpu()
    deterministic = bool(torch.equal(first, flat[: len(first)]))

    idx = np.sort(rng.choice(len(flat), min(DEVICE_CHECK_FRAMES, len(flat)), replace=False))
    cpu_tok = cpu_model.encode_indices(frames_to_float(frames[torch.from_numpy(idx).to(frames.device)].cpu()))
    device_agreement = float((cpu_tok == flat[idx]).float().mean())

    mismatches = 0
    for _ in range(ALIGNMENT_SAMPLES):
        e, t = int(rng.integers(E)), int(rng.integers(T1))
        with np.load(paths[e], allow_pickle=False) as z:
            f = torch.from_numpy(z["frames"][t].transpose(2, 0, 1).copy())[None].to(frames.device)
        mismatches += int(not torch.equal(model.encode_indices(frames_to_float(f)).cpu()[0], flat[e * T1 + t]))

    idx = np.sort(rng.choice(len(flat), min(ROUND_TRIP_FRAMES, len(flat)), replace=False))
    sel = torch.from_numpy(idx).to(frames.device)
    real = frames_to_float(frames[sel])
    recon = torch.cat([to_image(model.decode_indices(flat[idx[i : i + chunk]].to(frames.device)))
                       for i in range(0, len(idx), chunk)])
    metrics = object_metrics(recon, real)

    return {"deterministic": deterministic, "cpu_agreement": round(device_agreement, 6),
            "alignment_mismatches": f"{mismatches}/{ALIGNMENT_SAMPLES}",
            "round_trip": {k: round(v, 4) for k, v in metrics.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/vqvae_restart"))
    p.add_argument("--frozen", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--data", default="data/v1")
    p.add_argument("--out", type=Path, default=Path("data/v1_tokens"))
    p.add_argument("--chunk", type=int, default=10000)
    p.add_argument("--episodes-per-chunk", type=int, default=1000)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    model_hash = freeze(a.source, a.frozen)
    device = pick_device(a.device)
    model = load_model(a.frozen, device)
    cpu_model = load_model(a.frozen, torch.device("cpu"))
    assert model.num_codes <= np.iinfo(np.uint16).max + 1

    a.out.mkdir(parents=True, exist_ok=True)
    data_manifest = load_manifest(Path(a.data))
    splits = {}
    for split in data_manifest["splits"]:
        paths = split_paths(a.data, split)
        E = len(paths)
        parts = []
        for start in range(0, E, a.episodes_per_chunk):
            frames = torch.from_numpy(load_frames(paths[start : start + a.episodes_per_chunk])).to(device)
            parts.append(encode_all(model, frames, a.chunk).numpy().astype(np.uint16))
            del frames
        tokens = np.concatenate(parts).reshape(E, -1, 8, 8)
        np.save(a.out / f"{split}.npy", tokens)

        sub = np.sort(np.random.default_rng(VERIFY_SEED).choice(E, min(E, VERIFY_EPISODES), replace=False))
        frames = torch.from_numpy(load_frames([paths[i] for i in sub])).to(device)
        checks = verify(model, cpu_model, [paths[i] for i in sub], frames, tokens[sub], a.chunk)
        del frames
        usage = code_usage(torch.from_numpy(tokens.reshape(-1, 8, 8).astype(np.int64)), model.num_codes)
        splits[split] = {"file": f"{split}.npy", "shape": list(tokens.shape), "dtype": "uint16",
                         "code_usage": usage, "checks": checks}
        print(f"[{split}] {tokens.shape} {checks}")

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_data": str(a.data),
        "source_data_git_commit": data_manifest["git_commit"],
        "tokenizer": {"path": str(a.frozen / "model.pt"), "sha256": model_hash, "frozen_from": str(a.source),
                      "num_codes": model.num_codes, "grid": [8, 8]},
        "export_device": str(device),
        "git": git_state(),
        "alignment": "tokens[e, t] is the frame in which actions[e, t] is taken (D10); episodes in the "
                     "order of the source manifest; states/actions via load_split_states",
        "splits": splits,
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # The frozen tokenizer's manifest keeps a record of EVERY export made with it (v1_tokens, v2_tokens, ...),
    # instead of being overwritten by the latest one. An old single-export manifest is converted.
    fpath = a.frozen / "manifest.json"
    fman = json.loads(fpath.read_text()) if fpath.exists() else {}
    exports = fman.get("exports") or ([{"created": fman["created"], "out": fman["exported_to"], "git": fman["git"]}]
                                      if "exported_to" in fman else [])
    exports = [e for e in exports if e["out"] != str(a.out)]
    exports.append({"created": manifest["created"], "out": str(a.out), "data": str(a.data), "git": manifest["git"]})
    fpath.write_text(json.dumps({"tokenizer": manifest["tokenizer"], "exports": exports}, indent=2))
    print(f"wrote {a.out}/manifest.json")


if __name__ == "__main__":
    main()
