# World Model

An action-conditioned world model built from scratch: it watches a small 2D physics game and
learns to predict what happens next given the player's actions, entirely in a learned token space.
It's a scaled-down version of the idea behind IRIS, Genie and GameNGen. The goal is a complete
system I can **play inside** (no simulator running) and **plan inside**, with honest comparisons
at every step.

> Work in progress: tokenizer, GRU baseline and transformer done; playable demo next.

![Real vs imagined rollout](assets/rollout_contact.gif)

*Left: the real game. Then the GRU and the transformer, each given 8 real frames and the player's
actions, imagine the next 50 frames with no simulator. This is a randomly drawn test window with a
collision, and one where the transformer does well; a typical window and the worst one are
[below](#progress).*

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

**Dynamics (transformer)**
- **Predict all 64 cells of the next frame at once:** my first version generated tokens one by one,
  like a language model, and lost to the GRU in rollouts. Greedy decoding commits to an object's
  position from its first few cells. Predicting every cell in parallel removed that problem and needs
  one forward pass per frame instead of 64 (about 4 ms vs 67 ms, before decoding).
- **Attention is causal by frame, not by token:** a cell sees its whole frame, that frame's action
  and everything earlier. The target frame is never in the input, so nothing leaks.
- **Same size as the GRU** (5.7M vs 5.8M parameters), so the comparison is about architecture.

**Metrics**
- **Position error from decoded frames, against the true state:** puts token models and
  state-based models on the same pixel scale.
- **Median + divergence rate, not just the mean:** one exploding rollout can dominate a mean.
  Errors are capped at the arena diagonal, a vanished object counts as maximally wrong (so losing
  the ball can't look *better*), and "diverged" means the prediction stopped overlapping the true
  object for 3 steps in a row.
- **Confidence intervals from a paired bootstrap over whole episodes:** windows from one episode
  overlap, so resampling them separately would make the intervals too narrow. Scoring both models on
  the same resampled episodes cancels out how hard each episode is.

## Progress

**Done**
- Environment + dataset (10,000 training episodes; val/test/held-out splits by whole episode)
- State-based baselines (MLP, GRU): one-step error ~0.05 px; collisions dominate long-horizon error
- VQ-VAE tokenizer: ball never lost, 0.12 px position error, all 512 codes used
- Token GRU + rollout evaluation on val/test/held-out
- Multi-step training for the token GRU: self-corrupted context (replicated over 2 seeds)
- Causal transformer: beats the GRU baseline on test (one training seed so far)

**Rollout results** (test, 1500 windows, median position error in px, agent / ball, *k* steps after the
burn-in)

| method | k=1 | k=10 | k=25 | k=50 |
|---|---|---|---|---|
| object never moves | 2.46 / 1.05 | 17.95 / 7.88 | 26.87 / 13.06 | 27.59 / 17.53 |
| state GRU (sees true state) | 0.17 / 0.08 | 2.20 / 1.86 | 5.99 / 5.77 | 10.96 / 12.08 |
| state MLP (sees true state) | 0.04 / 0.03 | 0.58 / 0.32 | 2.39 / 1.46 | 6.66 / 6.42 |
| token GRU, teacher-forced | 0.29 / 0.33 | 1.98 / 1.63 | 5.02 / 4.43 | 9.87 / 8.82 |
| token GRU + self-corruption | 0.29 / 0.31 | 1.86 / 1.49 | 4.82 / 3.96 | 9.26 / 8.27 |
| transformer, one token at a time | 0.38 / 0.33 | 3.04 / 2.22 | 7.55 / 6.50 | 12.46 / 13.20 |
| **transformer, whole frame at once** | **0.24 / 0.24** | **1.51 / 1.00** | **3.85 / 3.05** | **8.29 / 7.78** |
| tokenizer floor (perfect tokens) | 0.15 / 0.19 | 0.15 / 0.19 | 0.15 / 0.18 | 0.15 / 0.18 |

Bold = best model that works from pixels only. The state models had a different training budget, so
this isn't a clean "tokens vs states" comparison. The two transformers also differ in training
length (20k steps one at a time, 40k for the whole-frame model).

![Horizon curves](assets/horizon.png)

*Median position error vs steps ahead on test (log scale). Grey lines are references.*

![Transformer minus GRU with 95% intervals](assets/lead_ci.png)

*Is the lead real, or luck in which test episodes were drawn? Transformer minus the self-corrupted
GRU, with a 95% interval at each step. The agent's lead holds at every step. The ball's lead holds up
to about step 43; after that the interval includes 0, so the result there is inconclusive.*

**Limits of this result**
- The intervals cover luck in the test episodes, not luck in training. The transformer has only one
  training seed.
- Collisions are still unsolved: in windows with a ball–agent contact, the ball's error at 50 steps is
  the same for both models (13.2 vs 13.1 px).
- With action timings not seen in training, the transformer's medians stay below the GRU's
  (ball at 25 steps: 3.03 vs 3.66 px for short holds, 2.19 vs 2.67 px for long ones). I haven't computed
  intervals for these.

![Typical rollout](assets/rollout_median.gif)

*A typical test rollout: the window closest to the transformer's median error, not hand-picked. Diff
panels: green = a real object the model missed, magenta = drawn in the wrong place. Objects stay
sharp, because discrete tokens don't blur; errors are mostly wrong positions.*

![Worst rollout](assets/rollout_worst_strip.png)

*The transformer's worst test window: it loses the ball within 5 steps, next to the agent, and
the ball never comes back. This is rare: the ball is missing in 0.3% of test rollouts at step 50 (GRU: 0.1%).*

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
  training doesn't improve the GRU's rollouts, so its drift has to be fixed some other way.
- **Generating the transformer's tokens one by one:** it had about half the GRU's loss per token, yet
  much worse rollouts (6.5 vs 4.0 px on the ball at 25 steps). A better one-step loss doesn't
  guarantee better rollouts.
- **Fine-tuning the transformer on its own rollouts:** the ball vanished from 34.5% of val rollouts by
  step 50. The control, trained on the same windows with true inputs, lost it in 0.1% and
  had lower position errors, so the control became the main model.

**What worked instead**
- **Self-corrupted context:** keep teacher forcing (the target is always the true next frame), but
  swap a random fraction of the input cells for the model's own 2-step-ahead predictions. The
  corruption looks like the model's real mistakes, and it can't spiral because it never goes more
  than 2 steps deep. Against a twin control (same windows, no corruption), it cut the ball's
  error at 25 steps by ~8–10% on val and test, on both seeds, with fewer divergent rollouts and
  the ball vanishing 3–9× less often. The cost is a slightly worse one-step loss. It does **not**
  fix collisions: long-horizon error in windows with a ball–agent contact is unchanged.
- **Parallel prediction plus more plain training for the transformer:** unlike the GRU, it kept
  improving with another 20k teacher-forced steps (val, ball at 25 steps: 4.0 → 3.2 px).

**Next**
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
| `worldmodel/models` | VQ-VAE tokenizer, state models, token GRU, token transformers |
| `worldmodel/training` | Losses and training steps |
| `worldmodel/eval` | Horizon metrics, probes, reconstruction and rollout evaluation |
| `worldmodel/planning` | Planning inside the learned model (planned) |
| `worldmodel/demo` | Imagination rollouts and the playable demo (planned) |
| `scripts/` | Runnable entry points (data collection, training, evaluation) |
| `configs/` | One YAML per experiment |
