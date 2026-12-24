"""README GIFs from games saved with the S key in scripts/play.py.

Usage:
    python scripts/demo_gifs.py --game runs/play/game_X.npz --steps 120 --out assets/play_demo.gif
    python scripts/demo_gifs.py --game runs/play/game_Z.npz --steps 150 --solo --size 384 --out assets/play.gif
    python scripts/demo_gifs.py --game runs/play/game_Y.npz --fork 262 --steps 40 --out assets/stuck_corner.gif

Replays the saved keys in the model, with the real simulator next to it on the same keys. The simulator starts
at the 8th real frame, or with --fork T at the model's own state after T imagined steps (positions read off the
frame, velocities from the last two frames): both then face the same situation and drift plays no part.
--solo leaves the simulator out: what the player saw.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from play import ACTION_NAMES, BG, IMAGINED, REAL, save_gif
from PIL import Image, ImageDraw, ImageFont

from worldmodel.demo.dream import DreamGame
from worldmodel.env import PhysicsConfig, State, render
from worldmodel.env.physics import step
from worldmodel.eval.recon import object_positions
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer
from worldmodel.training.device import pick_device


def positions(image):
    return object_positions(torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255)[0].numpy().astype(float)


def simulate(state, keys, cfg):
    frames = []
    for k in keys:
        state = step(state, int(k), cfg)
        frames.append(render(state, cfg))
    return frames


def save_fork(path, start, simulated, imagined, keys, first, fps, size=256):
    font, out = ImageFont.load_default(size=14), []
    for j in range(len(keys) + 1):
        sim, img = (start, start) if j == 0 else (simulated[j - 1], imagined[j - 1])
        key = "same position" if j == 0 else ACTION_NAMES[keys[j - 1]]
        canvas = Image.new("RGB", (2 * (size + 8) + 8, size + 34), BG)
        draw = ImageDraw.Draw(canvas)
        for c, (label, color, im) in enumerate([(f"SIMULATOR   {key}", REAL, sim),
                                                (f"IMAGINED  step {first + j}   {key}", IMAGINED, img)]):
            x = 8 + c * (size + 8)
            draw.text((x, 6), label, fill=color, font=font)
            draw.rectangle((x - 2, 24, x + size + 1, 27 + size), outline=color, width=2)
            canvas.paste(Image.fromarray(im).resize((size, size), Image.NEAREST), (x, 26))
        out.append(canvas)
    out[0].save(path, save_all=True, append_images=out[1:], loop=0,
                duration=[1000] + [round(1000 / fps)] * (len(out) - 2) + [1000])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--fork", type=int, default=None, help="start the simulator from the model's state at this step")
    p.add_argument("--solo", action="store_true", help="only the imagined game")
    p.add_argument("--size", type=int, default=256, help="panel width in px")
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    z, device, cfg = np.load(a.game), pick_device("auto"), PhysicsConfig()
    _, _, model = load_token_run(Path(str(z["run"])) / "model_best.pt", device)
    game = DreamGame(model, load_tokenizer(a.tokenizer / "model.pt", device), device)
    images = [game.reset(z["frames"], z["past_actions"])] + [game.step(int(k)) for k in z["keys"]]
    if a.fork is None:
        v, keys = z["state"], z["keys"][: a.steps]
        sim = [] if a.solo else simulate(State(v[0:2], v[2:4], v[4:6], v[6:8]), keys, cfg)
        save_gif(a.out, z["frames"], images[1 : len(keys) + 1], sim, keys, a.fps, a.size)
    else:
        keys = z["keys"][a.fork : a.fork + a.steps]
        now, before = positions(images[a.fork]), positions(images[a.fork - 1])
        sim = simulate(State(now[0], now[0] - before[0], now[1], now[1] - before[1]), keys, cfg)
        save_fork(a.out, images[a.fork], sim, images[a.fork + 1 : a.fork + len(keys) + 1], keys, a.fork, a.fps, a.size)
    print(f"{a.out}: {len(keys)} steps, {a.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
