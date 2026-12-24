"""Play the game inside the world model.

Usage:
    python scripts/play.py              # the transformer is the game; no simulator runs
    python scripts/play.py --compare    # the real simulator next to it, driven by the same keys

Every game starts with 8 real frames from the simulator, shown with a REAL label. The picture then waits on
the 8th for your first arrow key, and from there every frame is imagined.

Keys: arrows = thrust (hold them), R = new random start, Tab = switch mode (same start again),
S = save the game so far, Space = pause, Esc = quit.

S writes two files to --out (default runs/play/):
    game_<time>.npz   the 8 real frames and their 7 actions, the simulator state at the 8th, and every key since:
                      enough to replay the exact game in the model and in the simulator
    game_<time>.gif   what was on screen, from the first real frame on

Needs pygame: pip install -e ".[demo]"
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
import torch
from PIL import Image, ImageDraw, ImageFont

from worldmodel.demo.dream import DreamGame
from worldmodel.demo.start import random_start
from worldmodel.env.physics import DOWN, LEFT, NOOP, RIGHT, UP
from worldmodel.eval.recon import object_positions
from worldmodel.eval.token_rollout import load_token_run, load_tokenizer
from worldmodel.training.device import pick_device

ARROWS = {pygame.K_UP: UP, pygame.K_DOWN: DOWN, pygame.K_LEFT: LEFT, pygame.K_RIGHT: RIGHT}
ACTION_NAMES = ["none", "up", "down", "left", "right"]
BG, INK, DIM = (24, 24, 28), (240, 240, 240), (150, 150, 155)
REAL, IMAGINED = (70, 190, 120), (240, 150, 60)
HEADER, FOOTER, GAP = 44, 58, 12


class Keys:
    """Which action to take this step. The most recently pressed arrow that is still held wins; a tap shorter
    than one step still counts once."""

    def __init__(self):
        self.held, self.tapped = [], None

    def down(self, key):
        self.held = [k for k in self.held if k != key] + [key]
        self.tapped = key

    def up(self, key):
        self.held = [k for k in self.held if k != key]

    def clear(self):
        self.held, self.tapped = [], None

    def action(self) -> int:
        key = self.held[-1] if self.held else self.tapped
        self.tapped = None
        return NOOP if key is None else ARROWS[key]


def imagined_drift(image: np.ndarray, state: np.ndarray) -> list[float]:
    """Distance in px between the imagined and the true agent / ball (NaN = missing from the image)."""
    
    pos = object_positions(torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255)[0].numpy()
    return [float(np.linalg.norm(pos[0] - state[0:2])), float(np.linalg.norm(pos[1] - state[4:6]))]


def save_gif(path: Path, context, imagined, simulated, keys, fps: float, size: int = 256):
    """The real frames, then the imagined ones; the simulator on the left if there is one."""
    font, frames = ImageFont.load_default(size=14), []
    C = len(context)
    for t in range(C + len(imagined)):
        k = t - C + 1  # imagined step, 1 = the first
        left = [] if not simulated else [("SIMULATOR", REAL, context[t] if k < 1 else simulated[k - 1])]
        right = (f"REAL  frame {t + 1}/{C}", REAL, context[t]) if k < 1 else \
            (f"IMAGINED  step {k}   {ACTION_NAMES[keys[k - 1]]}", IMAGINED, imagined[k - 1])
        panels = left + [right]
        canvas = Image.new("RGB", (len(panels) * (size + 8) + 8, size + 34), BG)
        draw = ImageDraw.Draw(canvas)
        for j, (label, color, image) in enumerate(panels):
            x = 8 + j * (size + 8)
            draw.text((x, 6), label, fill=color, font=font)
            draw.rectangle((x - 2, 24, x + size + 1, 27 + size), outline=color, width=2)
            canvas.paste(Image.fromarray(image).resize((size, size), Image.NEAREST), (x, 26))
        frames.append(canvas)
    ms = round(1000 / fps)
    durations = [700 if t == C - 1 else ms for t in range(len(frames))]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


class App:
    def __init__(self, game, context_frames: int, compare: bool, scale: int, seed: int | None,
                 out: Path = Path("runs/play"), fps: float = 12, run: str = ""):
        self.out, self.fps, self.run = out, fps, run
        self.game, self.C, self.compare, self.size = game, context_frames, compare, 64 * scale
        self.rng = np.random.default_rng(seed)
        self.keys = Keys()
        pygame.init()
        pygame.display.set_caption("World model")
        self.font, self.small = pygame.font.Font(None, 28), pygame.font.Font(None, 22)
        self.new_start()

    def new_start(self):
        self.start_state = self.rng.bit_generator.state  # Tab replays the same start
        self.restart()

    def restart(self):
        self.rng.bit_generator.state = self.start_state
        self.frames, actions, env = random_start(self.rng, self.C)
        self.game.reset(self.frames, actions)
        self.past, self.start = actions, env.state.as_vector()  # for saving
        self.played, self.imagined, self.simulated, self.note = [], [], [], ""
        self.env = env if self.compare else None  # play mode has no simulator from here on
        self.intro, self.started, self.paused = 0, False, False
        self.image, self.real, self.action, self.drift, self.ms = self.frames[0], self.frames[0], NOOP, None, 0.0
        self.keys.clear()
        width = self.size * (2 if self.compare else 1) + GAP * (3 if self.compare else 2)
        self.screen = pygame.display.set_mode((width, HEADER + self.size + FOOTER))

    @property
    def waiting(self):
        return self.intro >= self.C - 1 and not self.started

    def handle(self, event) -> bool:
        """False = quit."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYUP and event.key in ARROWS:
            self.keys.up(event.key)
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_r:
                self.new_start()
            elif event.key == pygame.K_TAB:
                self.compare = not self.compare
                self.restart()
            elif event.key == pygame.K_s:
                self.save()
            elif event.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif event.key in ARROWS:
                self.keys.down(event.key)
                if self.waiting:
                    self.started = True
        return True

    def save(self):
        if not self.played:
            self.note = "nothing to save yet"
            return
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"game_{datetime.now():%Y%m%d_%H%M%S}"
        np.savez_compressed(path.with_suffix(".npz"), frames=self.frames, past_actions=self.past, state=self.start,
                            keys=np.array(self.played, dtype=np.int64), compare=self.compare, run=self.run)
        save_gif(path.with_suffix(".gif"), self.frames, self.imagined, self.simulated, self.played, self.fps)
        self.note = f"saved {path.name} ({len(self.played)} steps)"
        print(f"{self.note} to {self.out}")

    def tick(self):
        """One game step."""
        if self.paused:
            return
        if self.intro < self.C - 1:  # replay the real frames
            self.intro += 1
            self.image = self.real = self.frames[self.intro]
            if self.waiting:
                self.keys.clear()  # keys pressed during the intro don't start the game
            return
        if not self.started:
            return
        self.action = self.keys.action()
        t = time.perf_counter()
        self.image = self.game.step(self.action)
        self.ms = 1000 * (time.perf_counter() - t)
        self.played.append(self.action)
        self.imagined.append(self.image)
        if self.env is not None:
            self.real, _, _, _, info = self.env.step(self.action)
            self.simulated.append(self.real)
            self.drift = imagined_drift(self.image, info["state"])

    def panel(self, image, x, label, color):
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(image.swapaxes(0, 1)))
        self.screen.blit(pygame.transform.scale(surf, (self.size, self.size)), (x, HEADER))
        pygame.draw.rect(self.screen, color, (x - 3, HEADER - 3, self.size + 6, self.size + 6), 3)
        self.screen.blit(self.font.render(label, True, color), (x, 12))

    def draw(self):
        self.screen.fill(BG)
        if self.started and self.game.num_imagined:
            label, color = f"IMAGINED  step {self.game.num_imagined}", IMAGINED
        else:
            label, color = f"REAL  frame {self.intro + 1}/{self.C}", REAL
        x = GAP
        if self.compare:
            self.panel(self.real, x, "SIMULATOR", REAL)
            x += self.size + GAP
        self.panel(self.image, x, label, color)

        if self.paused:
            line = "paused"
        elif self.intro < self.C - 1:
            line = "the model is watching 8 real frames"
        elif not self.started:
            line = "simulator off. Press an arrow key to start" if not self.compare else "press an arrow key to start"
        else:
            line = f"action: {ACTION_NAMES[self.action]}   {self.ms:.0f} ms"
            if self.drift:
                agent, ball = ("missing" if np.isnan(d) else f"{d:.1f} px" for d in self.drift)
                line = f"action: {ACTION_NAMES[self.action]}   drift: agent {agent}, ball {ball}"
        if self.note:
            line += f"   |   {self.note}"
        y = HEADER + self.size + 10
        self.screen.blit(self.small.render(line, True, INK), (GAP, y))
        self.screen.blit(self.small.render("arrows  |  R new start  |  Tab compare  |  S save  |  Space pause", True, DIM),
                         (GAP, y + 22))
        pygame.display.flip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/token_transformer_parallel_rollout_control"))
    p.add_argument("--checkpoint", default="model_best.pt")
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer_v1"))
    p.add_argument("--compare", action="store_true", help="start in side-by-side mode")
    p.add_argument("--fps", type=float, default=12, help="game steps per second")
    p.add_argument("--scale", type=int, default=8, help="screen pixels per game pixel")
    p.add_argument("--seed", type=int, default=None, help="reproducible starts (default: random)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/play"), help="where S saves games")
    args = p.parse_args()

    device = pick_device(args.device)
    cfg, step, model = load_token_run(args.run / args.checkpoint, device)
    print(f"{cfg['name']} (step {step}) on {device}")
    game = DreamGame(model, load_tokenizer(args.tokenizer / "model.pt", device), device)
    app = App(game, model.max_frames, args.compare, args.scale, args.seed, args.out, args.fps, str(args.run))

    clock, next_tick = pygame.time.Clock(), time.perf_counter()
    running = True
    while running:
        for event in pygame.event.get():
            running = running and app.handle(event)
        now = time.perf_counter()
        if now >= next_tick:
            app.tick()
            next_tick = max(next_tick + 1 / args.fps, now)  # if a step is slow, don't rush to catch up
        app.draw()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
