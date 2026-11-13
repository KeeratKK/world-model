# World Model

An action-conditioned world model built from scratch. It learns how a small 2D physics
environment responds to an agent's actions:

- A **VQ-VAE** turns each frame into discrete tokens.
- A **causal transformer** predicts the next frame's tokens from earlier frames and actions. A
  GRU is the baseline.

The learned model can be **played like a game** (no simulator involved) and used for **planning**.

> Work in progress.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

| Path | Contents |
|---|---|
| `worldmodel/env` | 2D physics environment |
| `worldmodel/data` | Data collection, splits, datasets |
| `worldmodel/models` | Tokenizer, GRU and transformer dynamics |
| `worldmodel/training` | Training loops and checkpointing |
| `worldmodel/eval` | Metrics, probes, generalization tests |
| `worldmodel/planning` | Planning inside the learned model |
| `worldmodel/demo` | Imagination rollouts and the playable demo |
| `scripts/` | Runnable entry points |
