"""Inspect a dataset: per-split summary statistics, and a GIF of a few episodes per split.

Usage: python scripts/view_episodes.py --data data/v1 --seed 0 --num-gif 6
Writes runs/data_viewer/<dataset>/<split>.gif and stats.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worldmodel.data import load_episode, load_manifest, split_paths
from worldmodel.data.stats import episode_stats

ACTION_NAMES = ["none", "up", "down", "left", "right"]


def tile_gif(episodes, upscale: int, out: Path) -> None:
    """Put episodes side by side, with a 1-pixel white separator, and save as an animated GIF."""

    T = min(len(ep.frames) for ep in episodes)
    h, w, _ = episodes[0].frames[0].shape
    n = len(episodes)
    canvas = np.full((T, h, n * (w + 1) - 1, 3), 255, dtype=np.uint8)

    for i, ep in enumerate(episodes):
        canvas[:, :, i * (w + 1) : i * (w + 1) + w] = ep.frames[:T]

    images = [
        Image.fromarray(f).resize((f.shape[1] * upscale, f.shape[0] * upscale), Image.NEAREST)
        for f in canvas
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=33, loop=0)


def summarize(stats: list[dict]) -> dict:

    counts = np.sum([s["action_counts"] for s in stats], axis=0)
    contacts = np.array([s["contacts"] for s in stats])
    mean = lambda k: float(np.mean([s[k] for s in stats]))  # noqa: E731
    
    return {
        "episodes": len(stats),
        "action_frac": {a: round(float(c / counts.sum()), 3) for a, c in zip(ACTION_NAMES, counts)},
        "mean_action_run": round(mean("mean_action_run"), 2),
        "contacts_per_episode": {
            "mean": round(float(contacts.mean()), 2),
            "min": int(contacts.min()),
            "max": int(contacts.max()),
            "episodes_with_zero": int((contacts == 0).sum()),
        },
        "mean_ball_speed": round(mean("mean_ball_speed"), 3),
        "mean_agent_speed": round(mean("mean_agent_speed"), 3),
        "ball_resting_frac": round(mean("ball_resting_frac"), 3),
        "pos_range": [round(min(s["pos_min"] for s in stats), 2), round(max(s["pos_max"] for s in stats), 2)],
    }


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/v1"))
    parser.add_argument("--seed", type=int, default=0, help="chooses which episodes go in the GIFs")
    parser.add_argument("--num-gif", type=int, default=6)
    parser.add_argument("--upscale", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out = args.out or Path("runs/data_viewer") / args.data.name
    rng = np.random.default_rng(args.seed)
    manifest = load_manifest(args.data)

    report = {}
    for split in manifest["splits"]:
        paths = split_paths(args.data, split)
        episodes = [load_episode(p) for p in paths]
        report[split] = summarize([episode_stats(ep) for ep in episodes])

        pick = rng.choice(len(episodes), size=min(args.num_gif, len(episodes)), replace=False)
        tile_gif([episodes[i] for i in sorted(pick)], args.upscale, out / f"{split}.gif")

        r = report[split]
        print(
            f"{split:15s} n={r['episodes']:5d}  run={r['mean_action_run']:5.2f}  "
            f"contacts/ep={r['contacts_per_episode']['mean']:5.2f} "
            f"(zero: {r['contacts_per_episode']['episodes_with_zero']})  "
            f"ball_speed={r['mean_ball_speed']:.2f}  resting={r['ball_resting_frac']:.2f}  "
            f"pos={r['pos_range']}"
        )

    (out / "stats.json").write_text(json.dumps(report, indent=2))
    print(f"GIFs and stats.json written to {out}")


if __name__ == "__main__":
    main()
