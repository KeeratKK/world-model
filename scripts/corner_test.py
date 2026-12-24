"""Can the ball be pushed out of a corner in the model, as it can in the simulator? (step 7 diagnostic)

Usage:
    python scripts/corner_test.py --games runs/play

For games saved with S in scripts/play.py. Every 10th step at which the imagined ball sits in a bottom corner
(within 1.5 px of the floor and a side wall), the simulator is started from the imagined game's own state and
given the player's next 30 keys. Counts how often the ball leaves the corner in each, for the moments where the
imagined agent touches the ball. The 30-step stretches overlap, so the counts are not independent.
"""

import argparse
from pathlib import Path

import numpy as np
from demo_gifs import positions

from worldmodel.demo.dream import DreamGame
from worldmodel.env import PhysicsConfig, State
from worldmodel.env.physics import step
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer
from worldmodel.training.device import pick_device

AHEAD, EVERY, TOUCH = 30, 10, 10.0  # touch: centres closer than 10 px (the radii add up to 9)


def in_corner(ball):
    return (60 - ball[..., 1] < 1.5) & (np.minimum(ball[..., 0] - 4, 60 - ball[..., 0]) < 1.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=Path, default=Path("runs/play"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    a = p.parse_args()
    device, cfg, games = pick_device("auto"), PhysicsConfig(), {}
    tokenizer, rows = load_tokenizer(a.tokenizer / "model.pt", device), []
    for path in sorted(a.games.glob("*.npz")):
        z = np.load(path)
        run = str(z["run"])
        if run not in games:
            games[run] = DreamGame(load_token_run(Path(run) / "model_best.pt", device)[2], tokenizer, device)
        keys = z["keys"]
        q = np.stack([positions(x) for x in [games[run].reset(z["frames"], z["past_actions"])]
                      + [games[run].step(int(k)) for k in keys]])
        for t in range(2, len(keys) - AHEAD, EVERY):
            later = q[t + 1 : t + 1 + AHEAD]
            if not in_corner(q[t, 1]) or np.isnan(q[t - 1 : t + 1 + AHEAD]).any():
                continue
            if np.linalg.norm(later[:, 0] - later[:, 1], axis=-1).min() >= TOUCH:
                continue
            v = q[t] - q[t - 1]
            s, sim = State(q[t, 0].copy(), v[0], q[t, 1].copy(), v[1]), []
            for k in keys[t : t + AHEAD]:
                s = step(s, int(k), cfg)
                sim.append(s.ball_pos)
            rows.append((path.stem, t, bool((~in_corner(np.array(sim))).any()), bool((~in_corner(later[:, 1])).any())))
            print(f"{path.stem} step {t}: simulator {'out' if rows[-1][2] else 'stuck'}, model {'out' if rows[-1][3] else 'stuck'}")
    n = len(rows)
    print(f"{n} moments in {len({r[0] for r in rows})} games: ball leaves the corner in the simulator "
          f"{sum(r[2] for r in rows)}/{n}, in the model {sum(r[3] for r in rows)}/{n}")


if __name__ == "__main__":
    main()
