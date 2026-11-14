"""Collect, save and load episodes, plus the train/val/test/held-out split plan.

Storage: one compressed `.npz` file per episode, laid out as

    data/<dataset>/manifest.json
    data/<dataset>/<split>/ep_000000.npz

Each episode of T steps holds T+1 frames and states (including the reset observation) and T actions.
`actions[t]` is the action taken in `frames[t]`, which produced `frames[t + 1]`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from worldmodel.env import HeldRandomPolicy, PhysicsConfig, PhysicsEnv


@dataclass
class Episode:
    frames: np.ndarray  # (T+1, H, W, 3) uint8
    actions: np.ndarray  # (T,) int8
    states: np.ndarray  # (T+1, 8) float32, layout from State.as_vector()
    seed: int
    hold_min: int
    hold_max: int
    cfg: PhysicsConfig

    @property
    def num_steps(self) -> int:
        return len(self.actions)


@dataclass(frozen=True)
class SplitSpec:
    num_episodes: int
    seed_offset: int  # episode i uses seed base_seed + seed_offset + i
    hold_min: int
    hold_max: int


# Seed offsets are 1M apart, so splits never share a seed (and therefore never share an episode)
# as long as each has fewer than 1M episodes. 
# Held-out sets change only the policy's hold length:
# the physics and the starting states come from the same distribution as train.
DEFAULT_SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec(1000, 0, 4, 12),
    "val": SplitSpec(100, 1_000_000, 4, 12),
    "test": SplitSpec(100, 2_000_000, 4, 12),
    "heldout_jitter": SplitSpec(100, 3_000_000, 1, 3),
    "heldout_long": SplitSpec(100, 4_000_000, 20, 40),
}


def collect_episode(
    seed: int,
    num_steps: int = 200,
    hold_min: int = 4,
    hold_max: int = 12,
    cfg: PhysicsConfig = PhysicsConfig(),
    image_size: int = 64,
) -> Episode:
    """Run one episode of HeldRandomPolicy. The same arguments always give the same episode."""
    env = PhysicsEnv(cfg, image_size=image_size, max_steps=num_steps)
    obs, info = env.reset(seed=seed)

    # The policy gets its own random stream and ensures that the env and policy's randomness is independent
    # Use [seed, 1] instead of (seed) to make sure it doesnt correlate first actions with starting pos
    policy = HeldRandomPolicy(np.random.default_rng([seed, 1]), hold_min, hold_max)

    frames, states, actions = [obs], [info["state"]], []
    for _ in range(num_steps):
        action = policy()
        obs, _, _, _, info = env.step(action)
        actions.append(action)
        frames.append(obs)
        states.append(info["state"])

    return Episode(
        frames=np.stack(frames).astype(np.uint8),
        actions=np.array(actions, dtype=np.int8),
        states=np.stack(states).astype(np.float32),
        seed=seed,
        hold_min=hold_min,
        hold_max=hold_max,
        cfg=cfg,
    )


def save_episode(path: Path, ep: Episode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=ep.frames,
        actions=ep.actions,
        states=ep.states,
        seed=np.int64(ep.seed),
        hold_min=np.int64(ep.hold_min),
        hold_max=np.int64(ep.hold_max),
        physics_config=np.array(json.dumps(asdict(ep.cfg))),
    )


def load_episode(path: Path) -> Episode:
    with np.load(path, allow_pickle=False) as z:
        return Episode(
            frames=z["frames"],
            actions=z["actions"],
            states=z["states"],
            seed=int(z["seed"]),
            hold_min=int(z["hold_min"]),
            hold_max=int(z["hold_max"]),
            cfg=PhysicsConfig(**json.loads(str(z["physics_config"]))),
        )


def episode_seeds(base_seed: int, spec: SplitSpec) -> list[int]:
    return [base_seed + spec.seed_offset + i for i in range(spec.num_episodes)]


def load_manifest(root: Path) -> dict:
    return json.loads((Path(root) / "manifest.json").read_text())


def split_paths(root: Path, split: str) -> list[Path]:
    """Episode files for one split, in the order listed in the manifest."""
    root = Path(root)
    return [root / p for p in load_manifest(root)["splits"][split]["files"]]
