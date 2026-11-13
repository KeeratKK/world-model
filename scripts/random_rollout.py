"""Play the environment with a random policy and save a GIF, to check by eye that the physics looks right.

Usage: python scripts/random_rollout.py --seed 0 --steps 200
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from worldmodel.env import HeldRandomPolicy, PhysicsEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--upscale", type=int, default=4, help="enlarge frames so the GIF is easy to see")
    parser.add_argument("--out", type=Path, default=Path("runs/random_rollout.gif"))
    args = parser.parse_args()

    env = PhysicsEnv(max_steps=args.steps)
    obs, _ = env.reset(seed=args.seed)
    policy = HeldRandomPolicy(np.random.default_rng(args.seed))

    frames = [obs]
    for _ in range(args.steps):
        obs, _, terminated, truncated, _ = env.step(policy())
        frames.append(obs)
        if terminated or truncated:
            break

    images = [
        Image.fromarray(f).resize((f.shape[1] * args.upscale, f.shape[0] * args.upscale), Image.NEAREST)
        for f in frames
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=33, loop=0)
    print(f"saved {len(frames)} frames to {args.out}")


if __name__ == "__main__":
    main()
