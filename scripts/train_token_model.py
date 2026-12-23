"""Steps 5-6: train a token dynamics model, `model: gru` (TokenGRU), `model: transformer`
(TokenTransformer, raster order) or `model: parallel` (ParallelTokenTransformer: teacher forcing, or windows
ending in its own generated frames with rollout_depth > 0). GRU: teacher forcing, argmax feedback (feedback_steps > 0) or self-corruption
(corrupt_max_rate > 0). Transformer: teacher forcing, or corrupted context from a precomputed pool
(corruption: pool | control, design in worldmodel/data/corruption.py).

Usage:
    python scripts/train_token_model.py --config configs/token_gru.yaml
    python scripts/train_token_model.py --config configs/token_gru.yaml steps=2000 name=token_gru_quick
    python scripts/train_token_model.py --config configs/token_gru.yaml input_mode=learned name=token_gru_learned

Writes to runs/<name>/: config.yaml, metrics.csv (one row per evaluation), copy_baseline.json
(the copy-the-current-frame scores on the same val windows), model.pt (final weights incl. the
frozen codebook buffer, config, tokenizer hash, step) and model_best.pt (the same, at the eval with
the lowest val loss so far). metrics.csv also has tr_* columns: the same metrics on the first
`train_eval_episodes` train episodes.

Validation is teacher-forced, on fixed val windows of the training length (non-overlapping,
`window` transitions each, 6 per episode).

With corruption != "" metrics.csv also has the loss on the final frame by window kind, on fixed
corrupted windows generated once by the init checkpoint: ff_clean / ff_generated / ff_deleted (val) and
tr_ff_* (the first training windows, seen at the start). A tr_ff / ff gap that grows = memorization.
With depth_labels also ff_generated_deep (m = 6-7) and ff_deleted_deep (deep labels); ff_clean is then still
scored on the same windows as without it, ff_generated / ff_deleted on nearly the same.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from worldmodel.config import load_config, save_config
from worldmodel.data.corruption import (CLEAN, DELETED, GENERATED, MAX_M, CorruptionPool, build_replacements, error_by_m,
                                        deep_labelled, depth_labels, full_window, gather_windows, make_plan)
from worldmodel.data.tokens import check_aligned, load_codebook, load_split_tokens, load_token_manifest
from worldmodel.data.transitions import load_split_states, sample_windows
from worldmodel.env.physics import PhysicsConfig
from worldmodel.data.episodes import load_manifest
from worldmodel.eval.horizon import horizon_summary
from worldmodel.eval.token_metrics import AccuracyCounter, object_cell_masks
from worldmodel.eval.token_rollout import RECOVERY_BUCKETS, ball_loss_rates, ball_recovery_buckets, load_tokenizer, make_burn_in_windows, token_rollout_states
from worldmodel.models.parallel_transformer import ParallelTokenTransformer
from worldmodel.models.token_dynamics import TokenGRU
from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.training.csv_logger import CSVLogger
from worldmodel.training.device import pick_device, seed_everything
from worldmodel.training.rollout_corruption import rollout_train_step, sample_num_generated
from worldmodel.training.token_losses import loss_fn, masked_corruption_loss, pool_train_step, train_step


@dataclass
class TokenTrainConfig:
    name: str = "token_gru"  # run directory: <out_dir>/<name>
    data: str = "data/v1"  # raw episodes: actions and states (for object masks)
    tokens: str = "data/v1_tokens"  # exported token grids (D30)
    tokenizer: str = "runs/tokenizer_v1/model.pt"  # the frozen tokenizer: source of the codebook
    tokenizer_sha256: str = "172192c55925"  # tokens and codebook must come from this checkpoint
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # auto = cuda -> mps -> cpu
    model: str = "gru"  # "gru" (step 5), "transformer" (raster) or "parallel" (all 64 cells at once, D54)
    input_mode: str = "codebook"  # "codebook" (frozen z_q) or "learned" (the ablation)
    # ---- transformer and parallel ----
    d_model: int = 256
    n_layers: int = 7
    n_heads: int = 4
    dropout: float = 0.1
    max_frames: int = 9  # most frames forward reads: raster 9 (8 context + the predicted one), parallel 8 (context only)
    # ---- GRU only ----
    hidden: int = 512
    num_layers: int = 1
    head: str = "full"  # "full" (separate weights per cell and code) or "factorized" (per-cell features + shared map)
    head_dim: int = 64  # features per cell for the factorized head
    head_act: str = "none"  # "none" or "relu" between the factorized head's two Linears
    window: int = 32  # transitions per training window (same as the state GRU)
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 20000  # optimizer steps (D17)
    eval_every: int = 1000
    eval_chunk: int = 50  # val windows per forward pass (memory: logits are 128 KB per frame)
    warmup: int = 4  # first positions of a window, before h has seen enough frames to know velocity
    train_eval_episodes: int = 100  # train episodes scored like val (tr_* columns), to see the overfitting gap
    # ---- stage 2: feedback training (agreed 2026-12-16) ----
    init_from: str = ""  # checkpoint file to start from (fine-tuning); architecture fields must match it
    burn_in: int = 8  # C: true frames at the start of every feedback window (and of rollout eval)
    feedback_steps: int = 0  # N: steps fed the model's own argmax; 0 = plain teacher forcing on `window`
    train_window: int = 0  # transitions per TRAINING window when not feedback training; 0 = `window`
    corrupt_max_rate: float = 0.0  # > 0: corrupted_loss, per-window rate r ~ U(0, corrupt_max_rate)
    noise_seed: int = 1  # seed of the generator for ALL training noise (coin flips, corruption masks);
    #                      the data generator (window sampling) uses `seed`, so noise never shifts the data
    feedback_p: float = 1.0  # final probability of feeding the prediction (0 = the teacher-forced control)
    feedback_ramp: int = 0  # steps over which p rises linearly from 0 to feedback_p
    warmup_steps: int = 0  # linear LR warmup before the cosine decay (Adam's moments start empty)
    rollout_eval: bool = False  # also score imagine() rollouts on the val burn-in windows at every eval
    rollout_horizon: int = 50
    rollout_stride: int = 10
    rollout_every_nth: int = 1  # use every n-th val rollout window (3 = 500 of 1500; the transformer is slow)
    select_by: str = "val_loss"  # model_best.pt by "val_loss", or "rollout" (lowest ball median error at k=25)
    # ---- step 6: corrupted context for the transformer (agreed 2026-12-20) ----
    corruption: str = ""  # "" = off, "pool" = corrupted inputs, "control" = same windows and loss mask, true inputs
    pool_phases: int = 2  # the pool is regenerated by the current model at the start of every phase after the first
    pool_phase0: str = ""  # file from build_corruption_pool.py; "" = generate phase 0 at the start (slow at full size)
    pool_phase1: str = ""  # same for phase 1; must be generated by the resume_from checkpoint
    resume_from: str = ""  # continue this schedule from a checkpoint (its saved step). Fresh Adam moments. Use a new
    #                        `name`: metrics.csv starts again. init_from stays the ORIGINAL start (ff_* windows)
    resume_warmup: int = 200  # LR ramp after a resume, because Adam's moments start empty
    stop_step: int = 0  # stop here, but keep the LR schedule and pool plan of `steps` (0 = run to the end)
    corrupt_eval_windows: int = 1000  # val and train windows for the ff_* columns
    # ---- step 6: training windows ending in the parallel model's own rollout (rollout_corruption.py) ----
    rollout_depth: int = 0  # largest number m of generated frames in a window; 0 = off
    rollout_p_clean: float = 0.5  # share of windows with m = 0
    rollout_p_full: float = 0.25  # share with m = rollout_depth; the rest is uniform in between
    rollout_depth_control: bool = False  # the twin: same windows and m, true inputs
    depth_labels: bool = False  # rollout-depth label per context frame + the depth mix of windows (D50)


def parse_config() -> TokenTrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=None, help="YAML file; omitted fields keep defaults")
    p.add_argument("overrides", nargs="*", help="key=value pairs that override the file")
    a = p.parse_args()
    return load_config(TokenTrainConfig, a.config, a.overrides)


def load_split(cfg: TokenTrainConfig, split: str, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """tokens (E, T+1, 8, 8) int64, actions (E, T) int64, object (E, T+1, 8, 8) bool, on `device`.

    object[e, t] marks the cells of frame t containing either body (object_cell_masks, computed
    from the true states once per split).
    """
    tokens = load_split_tokens(cfg.tokens, split, expected_sha256=cfg.tokenizer_sha256)
    states, actions = load_split_states(cfg.data, split)
    check_aligned(tokens, actions)
    states = torch.from_numpy(states).double()  # float64 so the masks match the renderer exactly
    # in blocks of episodes: on a 10x train split, one call would hold several GB of float64 intermediates
    obj = torch.cat([object_cell_masks(states[i : i + 1000]).any(dim=-3) for i in range(0, len(states), 1000)])
    return torch.from_numpy(tokens).to(device), torch.from_numpy(actions).to(device), obj.to(device)


def make_val_windows(tokens: torch.Tensor, actions: torch.Tensor, obj: torch.Tensor, window: int) -> dict:
    """Fixed, non-overlapping windows over whole episodes, for teacher-forced validation.

    Window k of episode e covers frames window*k ... window*k + window (window+1 frames, so
    consecutive windows share one frame) and actions window*k ... window*k + window - 1.
    Returns {"tokens": (W, window+1, 8, 8), "actions": (W, window), "object": (W, window, 8, 8)},
    where "object" is the mask of each window's TARGET frames 1..window.
    """

    E, T = actions.shape
    n = T // window

    starts = torch.arange(n, device=tokens.device) * window
    t_idx = starts[:, None] + torch.arange(window + 1, device=tokens.device)  # (n, window+1)

    tok = tokens[:, t_idx].reshape(E * n, window + 1, *tokens.shape[2:])
    act = actions[:, t_idx[:, :-1]].reshape(E * n, window)
    ob = obj[:, t_idx[:, 1:]].reshape(E * n, window, *obj.shape[2:])

    return {"tokens": tok, "actions": act, "object": ob}


def copy_baseline(val: dict) -> dict:
    """Scores of 'the next frame equals the current one' on the same windows validate() uses."""

    counter = AccuracyCounter()
    cur = val["tokens"][:, :-1]
    counter.update(cur, val["tokens"][:, 1:], cur, val["object"])
    return counter.summary()


def save_checkpoint(path: Path, model, cfg: TokenTrainConfig, tokenizer_sha256: str, step: int | None = None) -> None:
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "tokenizer_sha256": tokenizer_sha256,
                "step": step}, path)


@torch.no_grad()
def validate(model, val: dict, chunk: int, warmup: int) -> dict:
    """Teacher-forced score on the fixed val windows. Called every `eval_every` steps.

    val:    make_val_windows output, on the device:
            "tokens" (W, L+1, 8, 8), "actions" (W, L), "object" (W, L, 8, 8) (object cells of the
            target frames 1..L)
    chunk:  windows per forward pass. All W windows at once would need W*L*64*K logits (~2.5 GB
            for val), so loop over slices of `chunk` windows.
    warmup: positions t < warmup in each window are excluded from acc_changed_late.

    Returns a dict of plain floats:
        val_loss:          mean per-cell cross-entropy over ALL cells of all W windows. Chunks can
                           differ in size (the last one), so weight each chunk's mean by its size;
                           the result must not depend on `chunk`.
        acc_all, acc_object, acc_changed:
                           AccuracyCounter summary over all positions, predictions = argmax
        acc_changed_late:  changed-cell accuracy over positions t >= warmup only. The gap to
                           acc_changed shows how much the first frames (no velocity yet) cost.
    """

    model.eval()

    W, L = val["actions"].shape
    counter = AccuracyCounter()
    late = AccuracyCounter()

    total_loss = 0.0
    total_cells = 0

    for start in range(0, W, chunk):
        end = min(W, start + chunk)

        tokens = val["tokens"][start:end]
        actions = val["actions"][start:end]

        loss, logits = loss_fn(model, tokens, actions)

        total_loss += loss.item() * tokens[:, 1:].numel()
        total_cells += tokens[:, 1:].numel()

        preds = logits.argmax(dim=-1)
        counter.update(preds, tokens[:, 1:], tokens[:, :-1], val["object"][start:end])
        late.update(preds[:, warmup:], tokens[:, warmup + 1:], tokens[:, warmup:-1], val["object"][start:end, warmup:])

    val_loss = total_loss / total_cells
    return {
        "val_loss": val_loss,
        **counter.summary(),
        "acc_changed_late": late.summary()["acc_changed"]
    }


ARCH_FIELDS = {
    "gru": ["tokenizer_sha256", "input_mode", "hidden", "num_layers", "head", "head_dim", "head_act"],
    "transformer": ["tokenizer_sha256", "input_mode", "d_model", "n_layers", "n_heads", "max_frames"],
    "parallel": ["tokenizer_sha256", "input_mode", "d_model", "n_layers", "n_heads", "max_frames"],
}


def build_model(cfg: TokenTrainConfig):
    codebook = load_codebook(cfg.tokenizer)
    if cfg.model == "gru":
        return TokenGRU(codebook, hidden=cfg.hidden, num_layers=cfg.num_layers, input_mode=cfg.input_mode,
                        head=cfg.head, head_dim=cfg.head_dim, head_act=cfg.head_act)
    if cfg.model == "transformer":
        return TokenTransformer(codebook, d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                                dropout=cfg.dropout, max_frames=cfg.max_frames, input_mode=cfg.input_mode,
                                depth_labels=cfg.depth_labels)
    if cfg.model == "parallel":
        return ParallelTokenTransformer(codebook, d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                                        dropout=cfg.dropout, max_frames=cfg.max_frames, input_mode=cfg.input_mode)
    raise ValueError(f"model must be 'gru', 'transformer' or 'parallel', got {cfg.model!r}")


def check_transformer_config(cfg: TokenTrainConfig) -> None:
    """Settings that belong to only some of the models."""
    if cfg.corruption not in ("", "pool", "control"):
        raise ValueError(f"corruption must be '', 'pool' or 'control', got {cfg.corruption!r}")
    if cfg.corruption and (cfg.model != "transformer" or not cfg.init_from):
        raise ValueError("corruption needs model=transformer and init_from (a trained model generates the frames)")
    if cfg.corruption and ((cfg.train_window or cfg.window) != 8 or cfg.max_frames != 9):
        raise ValueError("corruption: the pool's windows have 9 frames, so window=8 and max_frames=9")
    if cfg.depth_labels and cfg.corruption != "pool":
        raise ValueError("depth_labels needs corruption=pool: without generated frames every label is 0")
    if cfg.rollout_depth and cfg.model != "parallel":
        raise ValueError("rollout_depth needs model=parallel")
    if cfg.rollout_depth and not (2 <= cfg.rollout_depth <= cfg.max_frames and cfg.window == cfg.max_frames
                                  and cfg.rollout_p_clean + cfg.rollout_p_full <= 1 and not cfg.train_window):
        raise ValueError("rollout_depth: needs 2 <= rollout_depth <= max_frames = window, p_clean + p_full <= 1, no train_window")
    if cfg.model not in ("transformer", "parallel"):
        return
    if cfg.feedback_steps > 0 or cfg.corrupt_max_rate > 0:
        raise ValueError(f"{cfg.model}: feedback_steps and corrupt_max_rate are GRU only")
    for name, w in (("window", cfg.window), ("train_window", cfg.train_window or cfg.window)):
        read = w + 1 if cfg.model == "transformer" else w  # the raster model also reads the frame it predicts
        if read > cfg.max_frames:
            raise ValueError(f"{cfg.model}: {name}={w} reads {read} frames > max_frames={cfg.max_frames}")


ROLLOUT_KEYS = {  # metrics.csv column -> (body, statistic, step k)
    "roll_ball_med1": ("ball", "median", 1),
    "roll_agent_med1": ("agent", "median", 1),
    "roll_ball_med25": ("ball", "median", 25),
    "roll_agent_med25": ("agent", "median", 25),
    "roll_ball_med50": ("ball", "median", 50),
    "roll_agent_med50": ("agent", "median", 50),
    "roll_ball_div50": ("ball", "diverged", 50),
    "roll_agent_div50": ("agent", "diverged", 50),
    "roll_ball_miss50": ("ball", "missing", 50),
}


def init_model_from(model, cfg: TokenTrainConfig, path: str) -> None:
    """Load a checkpoint's weights (and centering buffers) into `model`, after checking it has the
    same architecture and tokenizer as cfg."""

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config"].get("model", "gru") != cfg.model:
        raise ValueError(f"{path} is a {ckpt['config'].get('model', 'gru')} checkpoint, config says {cfg.model}")
    fields = ARCH_FIELDS[cfg.model]
    mismatched = {k: (ckpt["config"][k], getattr(cfg, k)) for k in fields if ckpt["config"][k] != getattr(cfg, k)}
    
    if mismatched:
        raise ValueError(f"{path} does not match this config (checkpoint, config): {mismatched}")
    
    # A model with depth labels may start from one without: its depth_emb then stays at zero.
    adds_depth = cfg.depth_labels and not ckpt["config"].get("depth_labels", False)
    if ckpt["config"].get("depth_labels", False) and not cfg.depth_labels:
        raise ValueError(f"{path} has depth labels, this config doesn't")
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if unexpected or missing != (["depth_emb.weight"] if adds_depth else []):
        raise ValueError(f"{path}: missing {missing}, unexpected {unexpected}")
    print(f"initialised from {path} (step {ckpt.get('step')})")


def free_gpu_cache() -> None:
    """Give cached GPU memory back to the system. PyTorch keeps every freed buffer for reuse, but training,
    evals and generation use different sizes: without this the process grew to 24 GB during the pool
    refresh and stalled in swap (2026-12-21)."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_replacement_builder(cfg: TokenTrainConfig, run_dir: Path, tokenizer_sha256: str, device):
    """make_replacements(phase, plan, model) for CorruptionPool: read phase 0 from cfg.pool_phase0 (after
    checking it belongs to this run), generate everything else with the model and keep it in run_dir."""

    def make(phase: int, plan: dict, model) -> np.ndarray:
        file, generator = {0: (cfg.pool_phase0, cfg.init_from), 1: (cfg.pool_phase1, cfg.resume_from)}.get(phase, ("", ""))
        if file:
            if not generator:
                raise ValueError(f"{file}: pool_phase1 needs resume_from, the checkpoint that generated it")
            with np.load(file) as z:
                meta = json.loads(str(z["meta"]))
                if meta["checkpoint_sha256"] != hashlib.sha256(Path(generator).read_bytes()).hexdigest():
                    raise ValueError(f"{file} was generated by another checkpoint than {generator}")
                if any(k not in z or not np.array_equal(z[k], plan[k]) for k in plan):
                    raise ValueError(f"{file} has other windows than this config (seed, steps, batch_size, phases, depth_labels)")
                print(f"pool phase {phase}: {file}, {len(plan['m'])} windows", flush=True)
                return z["replacements"]
        t = time.time()
        free_gpu_cache()  # training and evals leave GBs in PyTorch's cache; generation needs its own
        # reloaded, not kept: ~1 GB that only the refresh needs
        tokens = load_split_tokens(cfg.tokens, "train", expected_sha256=cfg.tokenizer_sha256)
        states, actions = load_split_states(cfg.data, "train")
        phys = PhysicsConfig(**load_manifest(cfg.data)["physics_config"])
        repl = build_replacements(plan, tokens, actions, states, model, load_tokenizer(cfg.tokenizer, device), phys,
                                  device, batch=100,  # 500 needs ~15 GB on its own
                                  log=lambda s: (free_gpu_cache(), print(f"  pool phase {phase}: {s}", flush=True)))
        meta = {"phase": phase, "generator": "the model in training", "tokenizer_sha256": tokenizer_sha256,
                "wrong_changed_by_m": error_by_m(plan, tokens, repl)}
        np.savez_compressed(run_dir / f"pool_phase{phase}.npz", **plan, replacements=repl, meta=json.dumps(meta))
        print(f"pool phase {phase}: {len(repl)} windows in {time.time() - t:.0f}s, wrong changed cells by m "
              f"{meta['wrong_changed_by_m']}", flush=True)
        return repl

    return make


class CorruptEval:
    """Loss per cell on the final frame of fixed corrupted windows, by kind. The windows are generated
    once by the init checkpoint, so every eval (and the twin control) is scored on the same inputs."""

    KINDS = {"clean": CLEAN, "generated": GENERATED, "deleted": DELETED}

    def __init__(self, cfg: TokenTrainConfig, split: str, plan: dict, model, tokenizer, device):
        tokens = load_split_tokens(cfg.tokens, split, expected_sha256=cfg.tokenizer_sha256)
        states, actions = load_split_states(cfg.data, split)
        phys = PhysicsConfig(**load_manifest(cfg.data)["physics_config"])
        model.eval()
        repl = build_replacements(plan, tokens, actions, states, model, tokenizer, phys, device)
        x, a = gather_windows(tokens, actions, plan["episode"], plan["start"])
        self.tokens, self.actions = torch.from_numpy(x).to(device), torch.from_numpy(a).to(device)
        self.replacement = full_window(self.tokens, torch.from_numpy(repl.astype(np.int64)).to(device))
        self.m = torch.from_numpy(plan["m"]).to(device)
        self.depth, self.groups = None, {name: plan["kind"] == k for name, k in self.KINDS.items()}
        if "label_step" in plan:
            self.depth = torch.from_numpy(depth_labels(plan["label_step"])).to(device)
            for name, deep in (("generated", plan["m"] > MAX_M), ("deleted", deep_labelled(plan))):
                self.groups[f"{name}_deep"] = self.groups[name] & deep
                self.groups[name] = self.groups[name] & ~deep

    @torch.no_grad()
    def __call__(self, model, chunk: int = 100) -> dict:
        model.eval()
        out = []
        for i in range(0, len(self.tokens), chunk):
            s = slice(i, i + chunk)
            _, logits = masked_corruption_loss(model, self.tokens[s], self.replacement[s], self.m[s], self.actions[s],
                                               depth=None if self.depth is None else self.depth[s])
            ce = torch.nn.functional.cross_entropy(logits[:, -1].permute(0, 3, 1, 2), self.tokens[s][:, -1], reduction="none")
            out.append(ce.mean((1, 2)).cpu())
        loss = torch.cat(out).numpy()
        return {f"ff_{name}": float(loss[rows].mean()) for name, rows in self.groups.items()}


def build_corruption(cfg: TokenTrainConfig, run_dir: Path, tokenizer_sha256: str, model, train_tokens, train_actions, device):
    """(CorruptionPool or None, {column prefix: CorruptEval}) for cfg.corruption."""
    if not cfg.corruption:
        return None, {}
    make = make_replacement_builder(cfg, run_dir, tokenizer_sha256, device) if cfg.corruption == "pool" else None
    pool = CorruptionPool(train_tokens, train_actions, cfg.steps, cfg.batch_size, cfg.pool_phases, cfg.seed, make,
                          cfg.depth_labels)
    n_eval = min(cfg.corrupt_eval_windows, pool.steps_per_phase * cfg.batch_size)
    tokenizer = load_tokenizer(cfg.tokenizer, device)
    val_plan = make_plan(100, train_actions.shape[1], n_eval, 12345, cfg.depth_labels)  # fixed: not the run seed
    train_plan = {k: v[:n_eval] for k, v in pool.phase_plan(0).items()}
    corrupt_evals = {"": CorruptEval(cfg, "val", val_plan, model, tokenizer, device),
                     "tr_": CorruptEval(cfg, "train", train_plan, model, tokenizer, device)}
    at_init = {pre + k: v for pre, ev in corrupt_evals.items() for k, v in ev(model).items()}
    print("final-frame loss at init: " + " | ".join(f"{k} {v:.3f}" for k, v in at_init.items()), flush=True)
    return pool, corrupt_evals


class RolloutCheck:
    """imagine() on the val burn-in windows, decoded and scored with horizon_summary: the rollout
    numbers that teacher-forced val loss cannot show. ~8 s for 1500 windows on mps."""

    THRESHOLD = {"agent": 10.0, "ball": 8.0}  # 2 x radius, persist 3: as eval_token_models.py

    def __init__(self, cfg: TokenTrainConfig, device):
        self.device = device
        self.tokenizer = load_tokenizer(cfg.tokenizer, device)
        self.phys = PhysicsConfig(**load_manifest(cfg.data)["physics_config"])
        states, actions = load_split_states(cfg.data, "val")
        tokens = load_split_tokens(cfg.tokens, "val", expected_sha256=cfg.tokenizer_sha256)
        self.w = make_burn_in_windows(tokens, states, actions, cfg.burn_in, cfg.rollout_horizon, cfg.rollout_stride)
        self.w = {k: v if k == "starts" else v[:: cfg.rollout_every_nth] for k, v in self.w.items()}
        self.n_windows = len(self.w["s0"])

    def __call__(self, model) -> dict:
        pred = token_rollout_states(model, self.tokenizer, self.w, self.device)
        s = horizon_summary(pred, self.w["true"], self.phys, self.THRESHOLD)
        rates = {f"roll_ball_{k}": v for k, v in {**ball_loss_rates(pred), **ball_recovery_buckets(pred)}.items()}
        return {**{col: s[body]["all"][stat][k] for col, (body, stat, k) in ROLLOUT_KEYS.items()}, **rates}


def main():
    cfg = parse_config()
    check_transformer_config(cfg)
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    logger = CSVLogger(run_dir / "metrics.csv")

    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    tokenizer_sha256 = load_token_manifest(cfg.tokens)["tokenizer"]["sha256"]

    train_tokens, train_actions, train_obj = load_split(cfg, "train", device)
    val = make_val_windows(*load_split(cfg, "val", device), cfg.window)
    # The same windows and metrics on train episodes the model trains on: tr_* vs val shows overfitting
    # in accuracy terms (train far above val = memorizing; both equal = a capacity limit).
    n = cfg.train_eval_episodes
    train_eval = make_val_windows(train_tokens[:n], train_actions[:n], train_obj[:n], cfg.window)

    baseline = copy_baseline(val)
    (run_dir / "copy_baseline.json").write_text(json.dumps(baseline, indent=2))
    print(f"device {device} | train {tuple(train_tokens.shape)} | val windows {tuple(val['tokens'].shape)}")
    print("copy baseline: " + " | ".join(f"{k} {v:.3f}" for k, v in baseline.items()))

    model = build_model(cfg).to(device)
    if cfg.init_from:
        init_model_from(model, cfg, cfg.init_from)  # weights AND the centering stats from the checkpoint
    elif cfg.model == "gru":
        model.fit_input_stats(train_tokens, seed=cfg.seed)  # centering stats from TRAIN only, saved with the model

    if cfg.model == "gru":
        print(f"input centering: global scale {model.input_scale.item():.3f}")

    # Fixed evaluation windows are built with the init_from model, before any resumed weights are loaded.
    pool, corrupt_evals = build_corruption(cfg, run_dir, tokenizer_sha256, model, train_tokens, train_actions, device)

    start_step, last_step = 0, cfg.stop_step or cfg.steps
    if cfg.resume_from:
        init_model_from(model, cfg, cfg.resume_from)
        start_step = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)["step"]
    if not start_step < last_step <= cfg.steps:
        raise ValueError(f"nothing to do: start {start_step}, stop {last_step}, steps {cfg.steps}")

    rollout = RolloutCheck(cfg, device) if cfg.rollout_eval else None

    if rollout is not None:
        print(f"rollout check: {rollout.n_windows} val windows, burn-in {cfg.burn_in}, horizon {cfg.rollout_horizon}")

    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    def warmup_cosine(step: int, warmup: int, total: int) -> float:
        if step < warmup:
            return (step + 1) / warmup

        # fraction of cosine phase we've passed through
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, progress)))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: warmup_cosine(start_step + s, cfg.warmup_steps, cfg.steps) * (
            min(1.0, (s + 1) / cfg.resume_warmup) if start_step and cfg.resume_warmup else 1.0)
    )

    data_generator = torch.Generator().manual_seed(cfg.seed)
    noise_generator = torch.Generator().manual_seed(cfg.noise_seed)

    start_time = time.time()
    prev_loss_batch = []
    best_val = float("inf")
    if cfg.select_by not in ("val_loss", "rollout") or (cfg.select_by == "rollout" and rollout is None):
        raise ValueError("select_by must be 'val_loss', or 'rollout' with rollout_eval=true")
    if cfg.feedback_steps > 0 and cfg.corrupt_max_rate > 0:
        raise ValueError("feedback_steps and corrupt_max_rate are separate experiments: set only one")
    if rollout is not None and cfg.init_from:  # the starting point, for the before/after comparison
        at_start = rollout(model)
        print("rollout at init: " + " | ".join(f"{k} {v:.3f}" for k, v in at_start.items()), flush=True)
        if start_step and cfg.select_by == "rollout":  # the resumed checkpoint competes for model_best.pt too
            best_val = at_start["roll_ball_med25"]
            save_checkpoint(run_dir / "model_best.pt", model, cfg, tokenizer_sha256, step=start_step)
        free_gpu_cache()

    p = 0
    for step in range(start_step + 1, last_step + 1):

        if cfg.feedback_ramp == 0:
            p = cfg.feedback_p
        else:
            p = cfg.feedback_p * min(1.0, (step - 1) / cfg.feedback_ramp)

        if pool is not None:
            loss = pool_train_step(model, optimizer, pool, step, corrupt_inputs=cfg.corruption == "pool")
        elif cfg.rollout_depth > 0:
            token_batch, action_batch = sample_windows(train_tokens, train_actions, cfg.max_frames + cfg.rollout_depth, cfg.batch_size, data_generator)
            m = sample_num_generated(cfg.batch_size, cfg.rollout_depth, cfg.rollout_p_clean, cfg.rollout_p_full, noise_generator)
            loss = rollout_train_step(model, optimizer, token_batch, action_batch, m.to(device), not cfg.rollout_depth_control)
        elif cfg.feedback_steps > 0:
            token_batch, action_batch = sample_windows(train_tokens, train_actions, cfg.burn_in + cfg.feedback_steps, cfg.batch_size, data_generator)
            loss = train_step(model, optimizer, token_batch, action_batch, cfg.burn_in, p, noise_generator)
        else:
            train_window = cfg.train_window or cfg.window
            token_batch, action_batch = sample_windows(train_tokens, train_actions, train_window, cfg.batch_size, data_generator)
            if cfg.corrupt_max_rate > 0:
                loss = train_step(model, optimizer, token_batch, action_batch, cfg.burn_in, generator=noise_generator, corrupt_max_rate=cfg.corrupt_max_rate)
            else:
                loss = train_step(model, optimizer, token_batch, action_batch)

        lr_scheduler.step()

        prev_loss_batch.append(loss)

        if step % cfg.eval_every == 0 or step == last_step:
            val_metrics = validate(model, val, cfg.eval_chunk, cfg.warmup)
            tr = validate(model, train_eval, cfg.eval_chunk, cfg.warmup)
            train_metrics = {"tr_" + k.replace("val_", ""): v for k, v in tr.items()}  # tr_loss, tr_acc_*
            corrupt_metrics = {pre + k: v for pre, ev in corrupt_evals.items() for k, v in ev(model).items()}
            rollout_metrics = rollout(model) if rollout is not None else {}

            summary = {
                "step": step,
                "train_loss": float(np.mean(prev_loss_batch)),
                **val_metrics,
                **train_metrics,
                **corrupt_metrics,
                **rollout_metrics,
                "lr": lr_scheduler.get_last_lr()[0],
                "p": p,
                "time_s": time.time() - start_time
            }

            logger.log(summary)

            print(
                f"step {summary['step']:6d} | "
                f"train {summary['train_loss']:.4f} | "
                f"val {summary['val_loss']:.4f} | "
                f"all {summary['acc_all']:.3f} | "
                f"obj {summary['acc_object']:.3f} | "
                f"chg {summary['acc_changed']:.3f} (late {summary['acc_changed_late']:.3f}) | "
                f"tr chg {summary['tr_acc_changed']:.3f} | "
                f"lr {summary['lr']:.1e} | ",
                f"{summary['p']:.3f} | ",
                f"{summary['time_s']:5.0f}s",
                flush=True,
            )
            if corrupt_metrics:
                print("             final frame | " + " | ".join(f"{k} {v:.3f}" for k, v in corrupt_metrics.items()), flush=True)
            if rollout_metrics:
                r = rollout_metrics
                print(f"             rollout | k1 agent {r['roll_agent_med1']:.3f} ball {r['roll_ball_med1']:.3f} | ball med k25 {r['roll_ball_med25']:.2f} k50 {r['roll_ball_med50']:.2f} | "
                      f"agent med k25 {r['roll_agent_med25']:.2f} k50 {r['roll_agent_med50']:.2f} | "
                      f"div50 ball {r['roll_ball_div50']:.3f} agent {r['roll_agent_div50']:.3f} | "
                      f"ball missing k50 {r['roll_ball_miss50']:.3f} "
                      f"vanish {r['roll_ball_vanish']:.3f} recover {r['roll_ball_recover']:.3f}", flush=True)
                print("             ball lost at step: back within 10 | " + " | ".join(
                    f"{b.replace('_', '-')}: {r[f'roll_ball_back_{b}']}/{r[f'roll_ball_lost_{b}']}"
                    for b in RECOVERY_BUCKETS), flush=True)

            free_gpu_cache()
            prev_loss_batch = []

            # Best checkpoint by val loss, or by rollout error (select_by). Saved as we go, so a run that overfits
            # still leaves its best model behind, whenever it stops.
            score = summary["val_loss"] if cfg.select_by == "val_loss" else summary["roll_ball_med25"]
            if score < best_val:
                best_val = score
                save_checkpoint(run_dir / "model_best.pt", model, cfg, tokenizer_sha256, step=step)

    save_checkpoint(run_dir / "model.pt", model, cfg, tokenizer_sha256, step=last_step)


if __name__ == "__main__":
    main()
