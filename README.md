# World Model

An action-conditioned world model built from scratch: it watches a small 2D physics game and
learns to predict what happens next given the player's actions, entirely in a learned token space.
It's a scaled-down version of the idea behind IRIS, Genie and GameNGen. The goal is a complete
system I can **play inside** (no simulator running) and **plan inside**, with honest comparisons
at every step.

> Work in progress: tokenizer and GRU baseline done; transformer next.

<!-- GIF: real vs imagined rollout side by side, e.g. ![Real vs imagined](assets/real_vs_imagined.gif) -->
*GIF coming soon: real vs imagined rollout*

## Pipeline

```mermaid
flowchart LR
    env["2D physics env<br/>agent + ball, 5 actions"] --> data["Episodes<br/>frames, actions, true states"]
    data --> enc["VQ-VAE encoder"]
    enc --> tok["8x8 grid of tokens<br/>(512-code codebook)"]
    tok --> dyn["Dynamics model<br/>GRU baseline / causal transformer"]
    act["actions"] --> dyn
    dyn -->|"next-frame tokens<br/>(fed back in)"| dyn
    dyn --> dec["VQ-VAE decoder"]
    dec --> out["Imagined frames"]
    out --> eval["Evaluation<br/>object positions vs true state"]
    out --> demo["Playable demo"]
    out --> plan["Planning in imagination"]
```

1. **Environment:** a custom game: an agent disc pushed by thrust, a bouncing ball, gravity,
   collisions. I built it myself so I'd have the true state for evaluation.
2. **Tokenizer:** a VQ-VAE compresses each 64×64 frame into 64 discrete tokens, then gets frozen.
3. **Dynamics:** a model predicts the next frame's tokens from past tokens + actions, and rolls
   forward on its own predictions.
4. **Use it:** decode imagined tokens back into frames to play the game or plan inside the model.

## Key ML decisions

**Data and evaluation**
- **Custom environment instead of Atari:** I get the true positions and velocities, so I can measure
  errors in pixels instead of eyeballing frames.
- **Random policy that holds each action for several steps:** fresh random actions every step make
  the agent jitter in place, so the data would never cover fast motion or hard collisions.
- **Every result next to trivial baselines** (object never moves / keeps its velocity): "9 px off
  after 50 steps" means nothing until you know standing still is 17 px off.
- **Held-out action timings** (much shorter and longer action holds than in training) to test
  whether action conditioning generalizes.

**Tokenizer**
- **Discrete tokens + cross-entropy, not continuous latents + MSE:** a categorical prediction can
  keep a small object instead of blurring it away, and it lets the dynamics model express uncertainty.
- **MSE reconstruction loss, chosen by experiment:** L1 erased the ball (it predicts the per-pixel
  median, which is background), and sigmoid + MSE got stuck on black frames.
- **Error-weighted dead-code restarts:** the codebook collapsed to 10 of 512 codes. Unused codes now
  get re-seeded from poorly-reconstructed encoder outputs, which brought usage to 512/512.
- **Linear probe on the tokens:** a plain linear map recovers object positions to about 0.5–0.7 px (vs ~20 px for guessing the mean),
  evidence that the tokens actually encode *where* things are, not just what they look like.

**Dynamics (GRU baseline)**
- **Same output and loss as the transformer** (per-cell cross-entropy over 512 codes), so the
  GRU-vs-transformer comparison is fair.
- **Frozen codebook vectors as inputs:** reuses what the tokenizer learned, and rare tokens still
  get a meaningful input.
- **Input centering instead of LayerNorm:** the GRU collapsed to predicting the same frame every
  time. The large constant "background" part of every input acted like a growing bias and saturated
  the GRU's gates. LayerNorm doesn't remove it (it normalizes each sample, not each dimension), so
  I subtract the dataset mean per dimension instead.
- **Factorized output head:** the full head (16.8M of 20.5M parameters) memorized the training set.
  A per-cell feature vector + one shared map to codes cut parameters 3.5× and helped generalization.
- **Burn-in of 8 true frames before rollout:** one frame has no velocity. I measured accuracy on
  changing cells vs frames seen (0.15 → 0.46 → plateau ~0.60 by 6) and picked 8 for margin.

**Metrics**
- **Position error from decoded frames, against the true state:** puts token models and
  state-based models on the same pixel scale.
- **Median + divergence rate, not just the mean:** one exploding rollout can dominate a mean.
  Errors are capped at the arena diagonal, a vanished object counts as maximally wrong (so losing
  the ball can't look *better*), and "diverged" means the prediction stopped overlapping the true
  object for 3 steps in a row.

## Progress

**Done**
- Environment + dataset (10,000 training episodes; val/test/held-out splits by whole episode)
- State-based baselines (MLP, GRU): one-step error ~0.05 px; collisions dominate long-horizon error
- VQ-VAE tokenizer: ball never lost, 0.12 px position error, all 512 codes used
- Token GRU + rollout evaluation on val/test/held-out
- Multi-step training for the token GRU: self-corrupted context (replicated over 2 seeds)

**Rollout results** (val, median position error in px, ball, *k* steps after the burn-in)

| method | k=1 | k=10 | k=25 | k=50 |
|---|---|---|---|---|
| object never moves | 1.12 | 7.95 | 12.8 | 17.2 |
| state GRU (sees true state) | 0.09 | 1.94 | 5.81 | 12.6 |
| state MLP (sees true state) | 0.03 | 0.34 | 1.70 | 6.88 |
| token GRU, teacher-forced (pixels only) | 0.33 | 1.76 | 4.31 | 9.31 |
| **token GRU + self-corruption (pixels only)** | 0.33 | 1.58 | 3.90 | 8.98 |
| tokenizer floor (perfect tokens) | 0.19 | 0.18 | 0.18 | 0.18 |

The token GRU learns real dynamics from pixels alone and lands in the same range as the
state-based models. (The two GRUs had different training budgets, so this isn't a clean
"tokens beat states" claim.)

![Horizon curves](assets/horizon.png)

*Median position error vs steps ahead, for the agent (top) and the ball (bottom), on val, test
and the two held-out sets (log scale).*

![Real vs imagined rollout](assets/rollout_median.gif)

*A typical test rollout (the window closest to the median error, not hand-picked). Left: the real
episode. Then each model, given 8 real frames and the same actions, imagines 50 frames with no
simulator. Diff panels: green = a real object the model missed, magenta = drawn in the wrong place.
Objects stay sharp (discrete tokens don't blur), and the first ~10 steps are close to exact;
errors come from wrong positions after bounces and collisions.*

**What didn't work (and what I learned)**
- **Codebook collapse:** the default init made encoder outputs ~16× smaller than the codes, so
  one code won everything at step 0 and the rest never trained. Fixed with dead-code restarts.
- **LayerNorm before the GRU:** made things worse, not better (see input centering above). Lesson:
  normalization that's per-sample can't remove a per-dimension offset.
- **Full output head:** 79% accuracy on training episodes' changing cells vs 27% on val:
  memorization. Smaller head + 10× more data closed the gap.
- **Training on the model's own predictions (scheduled sampling):** meant to reduce drift in long
  rollouts. Instead the model learned that when its inputs are unreliable, the safest guess is
  "background", so objects vanished from 84–97% of rollouts. It seems the objective rewards
  blanking out what it can't pin down. A matched control (same everything, teacher-forced)
  recovered fully, which rules out the learning rate. It also showed that more teacher-forced
  training doesn't improve rollouts, so the drift has to be fixed some other way.

**What worked instead**
- **Self-corrupted context:** keep teacher forcing (the target is always the true next frame), but
  swap a random fraction of the input cells for the model's own 2-step-ahead predictions. The
  corruption looks like the model's real mistakes, and it can't spiral because it never goes more
  than 2 steps deep. Against a twin control (same windows, no corruption), it cut the ball's
  error at 25 steps by ~8–10% on val and test, on both seeds, with fewer divergent rollouts and
  the ball vanishing 3–9× less often. The cost is a slightly worse one-step loss. It does **not**
  fix collisions: long-horizon error in windows with a ball–agent contact is unchanged. That is
  the target for the transformer.

**Next**
- Causal transformer over interleaved frame and action tokens
- Playable demo: arrow keys drive the model, no simulator
- Planning in imagination: push the ball into a goal using only the model

<!-- GIF: playable demo, e.g. ![Playable demo](assets/demo.gif) -->
*GIF coming soon: playing the game inside the model*

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

| Path | Contents |
|---|---|
| `worldmodel/env` | 2D physics environment and renderer |
| `worldmodel/data` | Data collection, splits, token loading |
| `worldmodel/models` | VQ-VAE tokenizer, state models, token GRU |
| `worldmodel/training` | Losses and training steps |
| `worldmodel/eval` | Horizon metrics, probes, reconstruction and rollout evaluation |
| `worldmodel/planning` | Planning inside the learned model (planned) |
| `worldmodel/demo` | Imagination rollouts and the playable demo (planned) |
| `scripts/` | Runnable entry points (data collection, training, evaluation) |
| `configs/` | One YAML per experiment |
