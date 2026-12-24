"""Do two models push the ball out of a corner from the SAME start with the same keys? (step 8 diagnostic)

Usage:
    python scripts/corner_same_state.py --out runs/corner_same_state
    python scripts/corner_same_state.py --resting --games 6000 --out runs/corner_same_state_resting

corner_test.py replays saved keys, so each model reaches its own corner moments. Here every model gets identical
8-frame contexts and 30 identical keys:
  real starts: new simulator games (never a dataset seed), at most one moment per game, ball in a bottom corner.
      "resting" = the ball moved < 0.1 px over the 8 context frames, "arriving" = it moved more. Keys are held random
      actions, redrawn until the simulator's ball leaves the corner ("out") or, for the control group, stays.
  dream starts: cornered moments from the saved games, replayed in each model in turn. Reference: the simulator started
      from the decoded state. These moments overlap, so read the counts as examples, not as a rate.
In the corner = within 1.5 px of the floor and a side wall; out = not so at any of the 30 steps, or, for "ever lost",
the ball is missing at some step.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from worldmodel.data.frames import frames_to_float
from worldmodel.env import HeldRandomPolicy, PhysicsConfig, PhysicsEnv, State
from worldmodel.env.physics import step
from worldmodel.env.render import render
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer, positions_from_tokens
from worldmodel.models.parallel_transformer import imagine_parallel
from worldmodel.training.device import pick_device

C, AHEAD, TOUCH, SEED0 = 8, 30, 10.0, 200_000_000
RUNS = ["runs/token_transformer_parallel_rollout_control", "runs/token_transformer_parallel_rollout_control_s1"]


def in_corner(b):
    return (60 - b[..., 1] < 1.5) & (np.minimum(b[..., 0] - 4, 60 - b[..., 0]) < 1.5)


def leaves(state, keys, cfg):
    s, out = state.copy(), False
    for k in keys:
        s = step(s, int(k), cfg)
        out |= not in_corner(s.ball_pos)
    return out


def find_start(job):
    """One game -> (group, context frames, past actions, future keys) or None."""
    seed, want_out, resting = job
    cfg, env = PhysicsConfig(), PhysicsEnv(PhysicsConfig(), max_steps=200)
    env.reset(seed=seed)
    policy, rng = HeldRandomPolicy(np.random.default_rng([seed, 1])), np.random.default_rng([seed, 2])
    states, acts = [env.state.copy()], []
    for _ in range(200):
        acts.append(policy())
        states.append(step(states[-1], acts[-1], cfg))
    ball = np.array([s.ball_pos for s in states])
    ts = [t for t in range(C - 1, 201) if in_corner(ball[t])]
    if resting:
        ts = [t for t in ts if np.linalg.norm(ball[t - C + 1 : t + 1] - ball[t], axis=-1).max() < 0.1]
    if not ts:
        return None
    t = int(rng.choice(ts))
    for _ in range(300 if resting else 40):
        p = HeldRandomPolicy(rng)
        keys = [p() for _ in range(AHEAD)]
        if leaves(states[t], keys, cfg) == want_out:
            moved = np.linalg.norm(ball[t - C + 1 : t + 1] - ball[t], axis=-1).max()
            group = ("resting" if moved < 0.1 else "arriving") + (", simulator out" if want_out else ", simulator stays")
            frames = np.stack([render(s, cfg) for s in states[t - C + 1 : t + 1]])
            return group, frames, acts[t - C + 1 : t], keys
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--games", type=int, default=900, help="simulator games searched for corner moments")
    p.add_argument("--max-starts", type=int, default=260)
    p.add_argument("--resting", action="store_true", help="only starts with the ball at rest; skips the dream starts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--play", type=Path, default=Path("runs/play"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--out", type=Path, default=Path("runs/corner_same_state"))
    a = p.parse_args()
    device, cfg = pick_device("auto"), PhysicsConfig()
    tokenizer = load_tokenizer(a.tokenizer / "model.pt", device)
    models = [load_token_run(Path(r) / "model_best.pt", device)[2] for r in a.runs]
    names = [Path(r).name for r in a.runs]
    encode = lambda f: tokenizer.encode_indices(frames_to_float(torch.from_numpy(f).permute(0, 3, 1, 2)).to(device))  # noqa: E731
    where = lambda tok: positions_from_tokens(tokenizer, tok.flatten(0, 1)).reshape(*tok.shape[:2], 2, 2).astype(float)  # noqa: E731

    def outcome(ctx, acts):
        """-> per model: (ball leaves the corner, ball ever missing), each (N,)"""
        res = []
        for m in models:
            with torch.no_grad():
                q = where(imagine_parallel(m, ctx, torch.as_tensor(acts, device=device)))[:, :, 1]
            miss = np.isnan(q).any(-1)
            res.append(((~in_corner(q) & ~miss).any(1), miss.any(1)))
        return res

    lines = ["# Same corner starts, same keys", "", "## Real starts (one per game)", "",
             "| group | n | " + " | ".join(f"{n}: out / ever lost" for n in names) + " | last minus first, out [95% CI] |",
             "|---" * (len(names) + 3) + "|"]
    jobs = [(SEED0 + a.seed * 1_000_000 + g, g % 4 != 0 or a.resting, a.resting) for g in range(a.games)]
    with Pool(4) as pool:
        found = [x for x in pool.map(find_start, jobs, chunksize=20) if x]
    found = found[: a.max_starts]
    groups = np.array([f[0] for f in found])
    ctx = torch.stack([encode(f[1]) for f in found])
    res = outcome(ctx, np.array([list(f[2]) + f[3] for f in found], dtype=np.int64))
    rng = np.random.default_rng(a.seed)
    for g in sorted(set(groups)):
        i = np.flatnonzero(groups == g)
        d = res[-1][0][i].astype(float) - res[0][0][i]
        lo, hi = np.quantile(d[rng.integers(0, len(i), (5000, len(i)))].mean(1), [0.025, 0.975])
        lines.append(f"| {g} | {len(i)} | " + " | ".join(f"{o[i].sum()} ({o[i].mean():.0%}) / {m[i].sum()}" for o, m in res)
                     + f" | {d.mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")

    if a.resting:
        return save(a, lines)
    lines += ["", "## Dream starts (overlapping moments from the saved games)", "",
              "| moments reached by | n (games) | simulator out | " + " | ".join(f"{n}: out" for n in names) + " |",
              "|---" * (len(names) + 3) + "|"]
    saved = [np.load(f) for f in sorted(a.play.glob("*.npz"))]
    longest = max(len(z["keys"]) for z in saved)
    start = torch.stack([encode(z["frames"]) for z in saved])
    acts = np.stack([np.concatenate([z["past_actions"], z["keys"], np.zeros(longest - len(z["keys"]), int)]) for z in saved]).astype(np.int64)
    for m, name in zip(models, names):
        with torch.no_grad():
            tok = torch.cat([start, imagine_parallel(m, start, torch.as_tensor(acts, device=device))], 1)
        q, picks, sim = where(tok), [], []
        for g, z in enumerate(saved):
            for t in range(C + 1, C - 1 + len(z["keys"]) - AHEAD, 10):  # t indexes q; its action is acts[g, t]
                w = q[g, t - 1 : t + 1 + AHEAD]
                if np.isnan(w).any() or not in_corner(q[g, t, 1]):
                    continue
                v = q[g, t] - q[g, t - 1]
                s, path = State(q[g, t, 0].copy(), v[0], q[g, t, 1].copy(), v[1]), []
                for k in acts[g, t : t + AHEAD]:
                    s = step(s, int(k), cfg)
                    path.append((s.agent_pos, s.ball_pos))
                path = np.array(path)
                if not in_corner(path[:, 1]).all():  # the simulator gets it out: the case that matters
                    picks.append((g, t))
        if not picks:
            lines.append(f"| {name} | 0 | - |" + " - |" * len(names))
            continue
        r = outcome(torch.stack([tok[g, t - C + 1 : t + 1] for g, t in picks]),
                    np.stack([acts[g, t - C + 1 : t + AHEAD] for g, t in picks]))
        lines.append(f"| {name} | {len(picks)} ({len({g for g, _ in picks})}) | all | " + " | ".join(str(int(o.sum())) for o, _ in r) + " |")
    save(a, lines)


def save(a, lines):
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
