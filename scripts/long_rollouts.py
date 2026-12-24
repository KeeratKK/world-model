"""Does the game stay believable when played far past the 50 evaluated steps? (step 7 diagnostic)

Usage:
    python scripts/long_rollouts.py --games 200 --steps 500 --out runs/long_rollouts

Random starts (as in the demo) and the training policy's held random actions, played in the model and in the
simulator. Drift, the distance between the two, mixes small errors with chaos after a bounce. So the main check
here never compares the two games. It asks whether each move was legal FROM WHERE THE GAME ITSELF WAS:

    velocity = position[t] - position[t-1];  one simulator step from there;  residual = |result - position[t+1]|

Positions are centroids of decoded frames, so the residual has noise even for perfect physics, and the velocity
estimate is wrong right after a bounce. The reference row, the real game passed through the tokenizer and
measured in the same way, shows how much of the residual that explains.

"free" = the body is over 1 px from every wall and over 1.5 px from the other body at t-1, t and t+1; the rest
is "contact". Also reported: missing objects, how far the bodies overlap, and speeds. Writes <out>/summary.md.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.frames import frames_to_float
from worldmodel.demo.start import random_start
from worldmodel.env import HeldRandomPolicy, PhysicsConfig, State
from worldmodel.env.physics import step as physics_step
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer, positions_from_tokens
from worldmodel.models.parallel_transformer import imagine_parallel
from worldmodel.training.device import pick_device


def residuals(pos, actions, cfg):
    """pos (N, T+1, 2, 2), actions (N, T) -> residual (N, T, 2) of the move t -> t+1, NaN at t = 0 or if missing."""

    N, T = actions.shape
    out = np.full((N, T, 2), np.nan)
    ok = ~np.isnan(pos).any((-1, -2))

    for n in range(N):
        for t in range(1, T):
            if ok[n, t - 1 : t + 2].all():
                p, v = pos[n, t], pos[n, t] - pos[n, t - 1]
                s = physics_step(State(p[0].copy(), v[0].copy(), p[1].copy(), v[1].copy()), int(actions[n, t]), cfg)
                out[n, t] = np.linalg.norm(np.stack([s.agent_pos, s.ball_pos]) - pos[n, t + 1], axis=-1)
    return out


def free_moves(pos, cfg):
    """(N, T, 2) bool: body b touches nothing at t-1, t and t+1."""

    r = np.array([cfg.agent_radius, cfg.ball_radius])[:, None]
    wall = np.minimum(pos - r, cfg.arena_size - r - pos).min(-1) > 1.0  # (N, T+1, 2)
    apart = np.linalg.norm(pos[:, :, 0] - pos[:, :, 1], axis=-1) > r.sum() + 1.5

    clear = wall & apart[..., None]
    out = np.zeros_like(clear[:, 1:])
    out[:, 1:] = clear[:, :-2] & clear[:, 1:-1] & clear[:, 2:]

    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/token_transformer_parallel_rollout_control"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/long_rollouts"))
    a = p.parse_args()

    t0 = time.time()
    device, cfg = pick_device(a.device), PhysicsConfig()
    _, _, model = load_token_run(a.run / "model_best.pt", device)
    tokenizer = load_tokenizer(a.tokenizer / "model.pt", device)
    encode = lambda f: tokenizer.encode_indices(frames_to_float(torch.from_numpy(f).permute(0, 3, 1, 2)).to(device))  # noqa: E731

    ctx, past, keys, real_tok, states = [], [], [], [], []
    for g in range(a.games):

        frames, acts, env = random_start(np.random.default_rng([a.seed, g]), model.max_frames, cfg)
        policy = HeldRandomPolicy(np.random.default_rng([a.seed, g, 1]))
        keys.append([policy() for _ in range(a.steps)])
        real, st = [frames[-1]], [env.state.as_vector()]

        for k in keys[-1]:
            obs, *_, info = env.step(k)
            real.append(obs)
            st.append(info["state"])

        ctx.append(encode(frames))
        past.append(acts)
        real_tok.append(encode(np.stack(real)))
        states.append(st)

    ctx, real_tok, keys, states = torch.stack(ctx), torch.stack(real_tok), np.array(keys), np.array(states)
    print(f"real games: {time.time() - t0:.0f}s", flush=True)
    dreamt = imagine_parallel(model, ctx, torch.from_numpy(np.concatenate([np.array(past), keys], 1)).to(device))
    dreamt = torch.cat([ctx[:, -1:], dreamt], 1)
    print(f"imagined games: {time.time() - t0:.0f}s", flush=True)

    measure = lambda tok: positions_from_tokens(tokenizer, tok.flatten(0, 1)).reshape(a.games, a.steps + 1, 2, 2).astype(float)  # noqa: E731
    pos = {"real game (via tokenizer)": measure(real_tok), "imagined game": measure(dreamt)}
    true = states[:, :, [[0, 1], [4, 5]]]
    windows = [(1, 50), (51, 200), (201, a.steps)]
    np.savez_compressed((a.out.mkdir(parents=True, exist_ok=True) or a.out) / "positions.npz", true=true, actions=keys,
                        real=pos["real game (via tokenizer)"], imagined=pos["imagined game"])

    lines = [f"# {a.games} games of {a.steps} steps", "", "## Missing objects", "",
             "| game | body | games that ever lose it | back later | missing at the end | share of all steps |",
             "|---|---|---|---|---|---|"]

    for name, q in pos.items():
        for b, body in enumerate(("agent", "ball")):
            miss = np.isnan(q[:, 1:, b]).any(-1)
            lost = miss.any(1)
            first = miss.argmax(1)

            back = sum(bool((~miss[i, first[i] :]).any()) for i in np.flatnonzero(lost))
            lines.append(f"| {name} | {body} | {lost.sum()} | {back} | {miss[:, -1].sum()} | {miss.mean():.4f} |")

    lines += ["", "## One-step physics residual, px: median / p95 / p99 (share over 2 px)", "",
              "| game | body | situation | " + " | ".join(f"steps {lo}-{hi}" for lo, hi in windows) + " |",
              "|---" * (3 + len(windows)) + "|"]

    for name, q in pos.items():
        res, free = residuals(q, keys, cfg), free_moves(q, cfg)

        for b, body in enumerate(("agent", "ball")):
            for sit, mask in (("free", free), ("contact", ~free)):

                cells = []
                for lo, hi in windows:
                    x = res[:, lo - 1 : hi, b][mask[:, lo - 1 : hi, b]]
                    x = x[~np.isnan(x)]

                    m, p95, p99 = np.quantile(x, [0.5, 0.95, 0.99])
                    cells.append(f"{m:.2f} / {p95:.2f} / {p99:.2f} ({(x > 2).mean():.2%}, n={len(x)})")

                lines.append(f"| {name} | {body} | {sit} | " + " | ".join(cells) + " |")

    lines += ["", "## Overlap and speed", "",
              "| game | steps with overlap > 1 px | > 2 px | agent speed median / p99 | ball speed median / p99 |",
              "|---|---|---|---|---|"]

    for name, q in pos.items():
        
        gap = np.linalg.norm(q[:, 1:, 0] - q[:, 1:, 1], axis=-1) - cfg.agent_radius - cfg.ball_radius
        speed = np.linalg.norm(np.diff(q, axis=1), axis=-1)
        s = [np.nanquantile(speed[:, :, b], [0.5, 0.99]) for b in (0, 1)]
        lines.append(f"| {name} | {np.nanmean(gap < -1):.3%} | {np.nanmean(gap < -2):.3%} | "
                     + " | ".join(f"{m:.2f} / {h:.2f}" for m, h in s) + " |")

    drift = np.linalg.norm(pos["imagined game"] - true, axis=-1)
    shuffled = np.linalg.norm(np.roll(true, 1, axis=0) - true, axis=-1)  # two unrelated real games
    ks = [k for k in (10, 25, 50, 100, 200, 500) if k <= a.steps]
    lines += ["", "## Drift from the simulator, median px, agent / ball", "",
              "| | " + " | ".join(f"k={k}" for k in ks) + " |", "|---" * (len(ks) + 1) + "|"]
    for name, d in (("imagined game", drift), ("two unrelated real games", shuffled)):
        lines.append(f"| {name} | " + " | ".join(f"{np.nanmedian(d[:, k, 0]):.1f} / {np.nanmedian(d[:, k, 1]):.1f}" for k in ks) + " |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
