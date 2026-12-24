# World Model

An action-conditioned world model built from scratch: it watches a small 2D physics game and
learns to predict what happens next given the player's actions, entirely in a learned token space.
It's a scaled-down version of the idea behind IRIS, Genie and GameNGen. The goal is a complete
system I can **play inside** (no simulator running) and **plan inside**, with honest comparisons
at every step.

<p align="center">
  <img src="assets/play.gif" alt="Playing the game inside the transformer" width="400">
</p>

*Me playing the game **inside the transformer**. After 8 real frames, every frame is imagined by the model from my
key presses, with no simulator running. I picked this game because it went well; its failures are
[further down](#progress).*

> **Status:** the model is trained and playable. Next up: planning inside it with Monte Carlo tree search to push the
> ball into a goal, compared with a model-free PPO agent.

![Real vs imagined rollout](assets/rollout_contact.gif)

*Left: the real game. Then the GRU and the transformer, each given 8 real frames and the player's
actions, imagine the next 50 frames with no simulator. This is a randomly drawn test window with a
collision, and one where the transformer does well; a typical window and the worst one are
[below](#progress).*

## Architecture

![Architecture: frames become tokens, the transformer predicts the next tokens, the decoder turns them into the imagined frame](assets/architecture.svg)

1. **Environment.** A small 2D game: you push a disc around with the arrow keys, and it can hit a bouncing
   ball. There's gravity, friction and collisions. I built it so I'd have the *true state*: the exact
   position and speed of both objects at every step. The token models never see it. I only use it
   afterwards, to measure how far off their predictions are.

2. **Tokenizer (VQ-VAE encoder).** A 64×64 color frame is 12,288 numbers, and most of them are just
   background. The tokenizer shrinks it to 64 tokens. It splits the frame into an 8×8 grid and describes each
   square with one entry from a learned "codebook" of 512 patterns, similar to writing a picture with a
   512-word vocabulary. Predicting the next frame then means picking 64 words instead of thousands of
   pixel values.

3. **Dynamics model.** This is the part that learns how the game behaves. It gets the tokens of the recent
   frames plus the action taken in each one, and predicts the 64 tokens of the next frame. In training, its
   guess is compared with the tokens of the frame that really came next. Nobody gives it the rules: it has
   to work out gravity, bouncing and what each key does because that's the only way to guess well. I
   trained two versions, a GRU as the baseline and a transformer as the main model.

4. **Transformer and attention.** The transformer looks at the last 8 frames and their actions together.
   Attention lets every square of the grid look at every other square, in the current frame and the earlier ones,
   and decide which ones matter. One frame can't show how fast the ball is moving, but comparing its
   position across frames can. Squares can also see when the disc and the ball are about to touch. It can only
   look at the present and the past, never at the frame it's trying to predict.

   *The details:* 7 transformer blocks with 4 attention heads each, and 256 numbers per token (5.7M parameters in
   total). Each block is attention followed by a small feed-forward network (256 → 1024 → 256, GELU), with
   layer norm before each part, as in GPT-2. The input is 8 frames × (64 tokens + 1 action) = 520 tokens.
   Learned embeddings tell the model which square and which frame each token belongs to.

5. **VQ-VAE decoder.** The other half of the tokenizer. It turns 64 tokens back into a 64×64 picture, so we can
   see what the model predicted.

6. **Imagined frames.** To keep going, the predicted tokens are fed back in as the newest frame, together with
   the next action, and the model predicts again. After 8 steps it's working entirely from its own
   predictions, with no simulator running. That's what you play in the demo. To score it, I find the disc and
   the ball in the imagined frames and compare their positions with the true state from step 1.

**Trained in two stages, not all at once**

1. **Encoder + decoder, together.** They learn to compress a frame into tokens and rebuild it. Then they're
   **frozen** and never change again.
2. **Dynamics model, on its own.** Every training frame is turned into tokens once, and the GRU or transformer
   learns to predict the next frame's tokens.

Why not train everything together? If the encoder could still change while the dynamics model learns, it could
cheat: give every frame the same tokens, and the next frame becomes trivial to predict but
useless. Freezing it also means the GRU and the transformer are compared on exactly the same tokens.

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
- Causal transformer: beats the GRU baseline on test (two training seeds; the ball's lead at 50 steps is borderline)
- Playable demo: arrow keys drive the transformer, no simulator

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
| same, second training seed | 0.23 / 0.25 | 1.42 / 0.98 | 4.17 / 2.95 | 8.52 / 7.55 |
| tokenizer floor (perfect tokens) | 0.15 / 0.19 | 0.15 / 0.19 | 0.15 / 0.18 | 0.15 / 0.18 |

Bold = best model that works from pixels only. The state models had a different training budget, so
this isn't a clean "tokens vs states" comparison. The two transformers also differ in training
length (20k steps one at a time, 40k for the whole-frame model).

![Horizon curves](assets/horizon.png)

*Median position error vs steps ahead on test (log scale). Grey lines are references.*

![Transformer minus GRU with 95% intervals](assets/lead_ci.png)

*Is the lead real, or luck in which test episodes were drawn? Transformer (first seed) minus the self-corrupted
GRU, with a 95% interval at each step. The agent's lead holds at every step. The ball's lead holds up
to about step 43; after that the interval includes 0, so the result there is inconclusive.*

**Limits of this result**
- The intervals cover luck in the test episodes, not luck in training, so I retrained the transformer from scratch
  with a second seed. Up to 25 steps it beats the GRU on both objects at every step I tested (1, 5, 10, 25). At 50
  steps the agent's lead holds on both seeds, but the ball's is borderline: the interval just excludes 0 for the second
  seed (-1.73 to -0.04 px) and includes it for the first.
- The GRU's seeds share one base model, so its training luck is only partly covered.
- Collisions are still unsolved: in windows with a ball–agent contact, the ball's error at 50 steps is
  the same for both models (13.2 vs 13.1 px, first transformer seed).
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

**Playing inside the model**

![Playing inside the model](assets/play_demo.gif)

*Me playing, with the simulator replaying the same key presses on the left. After 8 real frames the
right side is generated by the transformer alone, about 4 ms per step on Apple silicon. The two drift apart,
but the imagined game keeps behaving like the real one.*

- **Moves stay physical in long games.** Over 200 random-play games of 500 steps, I advanced the simulator one
  step from the model's *own* positions and compared. Free-flight moves were typically 0.3–0.4 px off,
  about the measurement noise, and no worse at step 500 than at the start.
- **The ball disappeared at some point in 14 of those 200 games**, mostly right after the agent touched it.
- **The ball goes dead.** Late in long games it sits in a bottom corner 23% of the time (4% in the real
  game), and pushing it often does nothing. In my own games, I started the simulator from 19 moments where I
  touched a cornered ball: with the same keys it came out 19 times in the simulator and 8 times in the
  model. (Many of these moments overlap, so this isn't an exact rate.)
- **A resting ball is the hard case.** I gave both transformer seeds identical real starts with the ball in a corner, and
  key presses that get it out in the simulator. If the ball had only just arrived, it came out 89% / 91% of the time
  (251 starts). If it had been at rest for 8 frames, 21% / 46% (56 starts). The likely cause is rare data: in 2 million
  training steps, a resting ball is pushed out of a corner only 29 times.

![Ball stuck in a corner](assets/stuck_corner.gif)

*The stuck corner: both sides start from the same position and get the same keys. Only the simulator's
ball moves.*

**Next**
- Fine-tune on more corner and contact situations, and check whether that frees the ball
- Planning in imagination: push the ball into a goal with Monte Carlo tree search inside the model
- Compare with PPO, a model-free agent, on success per real environment step

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,demo]"
pytest
```

Play the game inside the model (needs the trained checkpoints in `runs/`, which are not in the repo yet):

```bash
python scripts/play.py            # arrows = thrust, R = new start, Tab = compare with the simulator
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
| `worldmodel/demo` | The playable demo: step loop and real starting positions |
| `scripts/` | Runnable entry points (data collection, training, evaluation) |
| `configs/` | One YAML per experiment |
