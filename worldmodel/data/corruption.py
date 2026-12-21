"""Step 6, corrupted training for the transformer: which windows are corrupted, how, and with what.

Design (agreed 2026-12-20). Every training window has F = 9 frames: context frames 0..7 and the
final frame 8. Exactly one kind per window, never mixed:

    CLEAN      25%  m = 0
    GENERATED  60%  m ~ uniform 1..5: the m most recent context frames are replaced by frames the
                    model really generated (greedy, each fed back in) from the true older ones
    DELETED    15%  m from DELETE_PROBS (mostly 1-2): the m most recent context frames are the
                    true frames re-rendered WITHOUT the ball and tokenized again

m <= 5 leaves at least 3 true context frames, so position and velocity can still be inferred and
the target stays reachable (with m = 7, generated frames are ~11 px off for the agent). Really generated
frames, not teacher-forced argmax as in the GRU's corrupted_loss: teacher forcing shows the model
the true earlier cells of the frame it predicts, so its errors stay at one-step size whatever m is.

The plan (which window, which kind, which m) depends only on the seed, not on any model. A twin
control therefore trains on the same windows with the same loss mask. Windows are drawn without
replacement over the WHOLE run, so no (input, target) pair is ever seen twice, also across phases.
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel.data.frames import frames_to_float
from worldmodel.env.physics import PhysicsConfig, State
from worldmodel.env.render import render
from worldmodel.models.token_generation import imagine_transformer

FRAMES = 9
CONTEXT = FRAMES - 1
MAX_M = 5
CLEAN, GENERATED, DELETED = 0, 1, 2
KIND_PROBS = (0.25, 0.60, 0.15)
DELETE_PROBS = (0.4, 0.3, 0.1, 0.1, 0.1)  # m = 1..5


def make_plan(n_episodes: int, T: int, n: int, seed: int) -> dict[str, np.ndarray]:
    """n distinct windows in training order: {"episode", "start", "kind", "m"}, each (n,) int64.

    Window i covers frames start .. start+8 of its episode and actions start .. start+7.
    """
    n_starts = T - CONTEXT + 1
    if n > n_episodes * n_starts:
        raise ValueError(f"{n} distinct windows requested, only {n_episodes * n_starts} exist")
    rng = np.random.default_rng(seed)
    flat = rng.choice(n_episodes * n_starts, size=n, replace=False)
    kind = rng.choice(3, size=n, p=KIND_PROBS)
    m_generated = rng.integers(1, MAX_M + 1, size=n)
    m_deleted = 1 + rng.choice(MAX_M, size=n, p=DELETE_PROBS)
    m = np.where(kind == GENERATED, m_generated, np.where(kind == DELETED, m_deleted, 0))
    return {"episode": flat // n_starts, "start": flat % n_starts, "kind": kind, "m": m}


def gather_windows(tokens, actions, episode, start):
    """tokens (B, 9, 8, 8) and actions (B, 8) of the given windows (arrays or tensors alike)."""
    t = start[:, None] + (torch.arange(FRAMES, device=start.device) if torch.is_tensor(start) else np.arange(FRAMES))
    return tokens[episode[:, None], t], actions[episode[:, None], t[:, :-1]]


@torch.no_grad()
def generated_frames(model, tokens: torch.Tensor, actions: torch.Tensor, m: int) -> torch.Tensor:
    """(B, m, 8, 8): context frames 8-m..7, generated greedily from the true frames 0..7-m."""
    return imagine_transformer(model, tokens[:, : CONTEXT - m], actions[:, : CONTEXT - 1])


def ball_free_frames(states: np.ndarray, cfg: PhysicsConfig) -> np.ndarray:
    """(N, 8) true states -> (N, 3, 64, 64) uint8 frames with the agent only (ball moved off-screen)."""
    out = np.empty((len(states), 3, 64, 64), np.uint8)
    away, zero = np.full(2, -1000.0), np.zeros(2)
    for i, s in enumerate(states):
        out[i] = render(State(s[0:2], zero, away, zero), cfg).transpose(2, 0, 1)
    return out


def build_replacements(plan, tokens, actions, states, model, tokenizer, cfg, device, batch=500, log=None) -> np.ndarray:
    """(n, 5, 8, 8) uint16: slot j replaces context frame 3+j. Slots of frames that are not
    corrupted hold the true tokens. Arrays are whole splits (NumPy); the model must be in eval mode."""
    if model.training:
        raise ValueError("call model.eval() first: dropout would change the generated frames")
    true, acts = gather_windows(tokens, actions, plan["episode"], plan["start"])
    out = true[:, CONTEXT - MAX_M : CONTEXT].astype(np.uint16)

    for m in range(1, MAX_M + 1):
        rows = np.flatnonzero((plan["kind"] == GENERATED) & (plan["m"] == m))
        for i in range(0, len(rows), batch):
            r = rows[i : i + batch]
            x = torch.from_numpy(true[r]).long().to(device)
            a = torch.from_numpy(acts[r]).long().to(device)
            out[r, MAX_M - m :] = generated_frames(model, x, a, m).cpu().numpy()
        if log:
            log(f"generated m={m}: {len(rows)} windows")

    rows = np.flatnonzero(plan["kind"] == DELETED)
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        w, slot = np.nonzero(np.arange(MAX_M)[None] >= MAX_M - plan["m"][r][:, None])
        t = plan["start"][r[w]] + CONTEXT - MAX_M + slot
        img = torch.from_numpy(ball_free_frames(states[plan["episode"][r[w]], t], cfg)).to(device)
        out[r[w], slot] = tokenizer.encode_indices(frames_to_float(img)).cpu().numpy()
    if log:
        log(f"ball deleted: {len(rows)} windows")
    return out


def full_window(tokens: torch.Tensor, replacements: torch.Tensor) -> torch.Tensor:
    """Pool rows (B, 5, 8, 8) -> (B, 9, 8, 8) aligned with the window, the `replacement` argument
    of masked_corruption_loss. Frames without a pool slot hold the true tokens."""
    out = tokens.clone()
    out[:, CONTEXT - MAX_M : CONTEXT] = replacements.to(tokens.dtype)
    return out


def error_by_m(plan, tokens, replacements) -> dict[int, float | None]:
    """Share of changed cells that are wrong in the LAST context frame of generated windows, per m."""
    e, t = plan["episode"], plan["start"] + CONTEXT - 1
    target, before, last = tokens[e, t], tokens[e, t - 1], replacements[:, -1]
    out = {}
    for m in range(1, MAX_M + 1):
        r = (plan["kind"] == GENERATED) & (plan["m"] == m)
        changed = target[r] != before[r]
        out[m] = round(float((last[r] != target[r])[changed].mean()), 4) if changed.any() else None
    return out


class CorruptionPool:
    """The training windows of a whole run, in order, one phase of replacement frames at a time.

        pool.phases            number of phases
        pool.steps_per_phase   optimizer steps per phase
        pool.batch_size        windows per step
        pool.phase             the phase that is loaded now, or None before the first load
        pool.load(p, model)    make phase p current. May take long: phases without a file are
                               generated by `model` (the refresh). Restores the model's mode.
        pool.batch(rows)       (tokens, replacement, m, actions) for a slice of the CURRENT phase's
                               rows, 0 .. steps_per_phase*batch_size - 1, ready for masked_corruption_loss

    tokens, actions: the whole train split as tensors on the training device.
    make_replacements(phase, plan, model) -> (n, 5, 8, 8) array. None for the twin control: it never
    reads the replacements, so batch() returns the true tokens in their place.
    """

    def __init__(self, tokens, actions, steps, batch_size, phases, seed, make_replacements=None):
        if steps % phases:
            raise ValueError(f"steps={steps} is not divisible by phases={phases}")
        self.tokens, self.actions = tokens, actions
        self.steps_per_phase, self.batch_size, self.phases = steps // phases, batch_size, phases
        self.make_replacements = make_replacements
        self.plan = make_plan(actions.shape[0], actions.shape[1], steps * batch_size, seed)
        self.phase = None

    def phase_plan(self, phase: int) -> dict[str, np.ndarray]:
        n = self.steps_per_phase * self.batch_size
        return {k: v[phase * n : (phase + 1) * n] for k, v in self.plan.items()}

    def load(self, phase: int, model) -> None:
        if not 0 <= phase < self.phases:
            raise ValueError(f"phase {phase} does not exist, only 0..{self.phases - 1}")
        plan = self.phase_plan(phase)
        repl = None
        if self.make_replacements is not None:
            was_training = model.training
            model.eval()
            repl = self.make_replacements(phase, plan, model)
            model.train(was_training)
            if repl.shape != (len(plan["m"]), MAX_M, 8, 8):
                raise ValueError(f"replacements have shape {repl.shape} for {len(plan['m'])} windows")
            repl = torch.from_numpy(repl.astype(np.int16)).to(self.tokens.device)  # codes < 512
        self._rows = {k: torch.from_numpy(plan[k]).to(self.tokens.device) for k in ("episode", "start", "m")}
        self._repl, self.phase = repl, phase

    def batch(self, rows: slice):
        if self.phase is None:
            raise RuntimeError("no phase loaded: call pool.load(0, model) first")
        n = len(self._rows["m"])
        if rows.start is None or rows.stop is None or not 0 <= rows.start < rows.stop <= n:
            raise IndexError(f"rows {rows} outside the phase's {n} windows")
        tokens, actions = gather_windows(self.tokens, self.actions, self._rows["episode"][rows], self._rows["start"][rows])
        replacement = tokens if self._repl is None else full_window(tokens, self._repl[rows])
        return tokens, replacement, self._rows["m"][rows], actions
