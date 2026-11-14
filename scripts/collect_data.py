"""Generate the dataset: every split in DEFAULT_SPLITS, one .npz per episode, plus a manifest.

Usage: python scripts/collect_data.py --seed 0 --out data/v1
       python scripts/collect_data.py --seed 0 --out data/tiny --scale 0.01   # quick smoke run
"""

import argparse
import json
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from worldmodel.data import DEFAULT_SPLITS, collect_episode, episode_seeds, save_episode
from worldmodel.env import PhysicsConfig


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="base seed; each split adds its own offset")
    parser.add_argument("--out", type=Path, default=Path("data/v1"))
    parser.add_argument("--steps", type=int, default=200, help="steps per episode")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every split's size by this")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if (args.out / "manifest.json").exists() and not args.overwrite:
        raise SystemExit(f"{args.out} already has a dataset; pass --overwrite to replace it")

    cfg = PhysicsConfig()
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "base_seed": args.seed,
        "steps_per_episode": args.steps,
        "image_size": 64,
        "physics_config": asdict(cfg),
        "splits": {},
    }

    for name, spec in DEFAULT_SPLITS.items():
        spec = replace(spec, num_episodes=max(1, round(spec.num_episodes * args.scale)))
        files = []
        for seed in tqdm(episode_seeds(args.seed, spec), desc=name):
            ep = collect_episode(seed, args.steps, spec.hold_min, spec.hold_max, cfg)
            rel = Path(name) / f"ep_{seed:08d}.npz"
            save_episode(args.out / rel, ep)
            files.append(str(rel))
        manifest["splits"][name] = {**asdict(spec), "files": files}

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(len(s["files"]) for s in manifest["splits"].values())
    print(f"wrote {total} episodes to {args.out}")


if __name__ == "__main__":
    main()
