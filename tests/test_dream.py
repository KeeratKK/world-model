"""Spec for DreamGame (worldmodel/demo/dream.py), plus tests of random_start."""

import numpy as np
import pytest
import torch

from worldmodel.data.episodes import collect_episode
from worldmodel.demo.dream import DreamGame
from worldmodel.demo.start import EPISODE_STEPS, START_SEED_OFFSET, random_start
from worldmodel.env import physics
from worldmodel.models.parallel_transformer import ParallelTokenTransformer, imagine_parallel

C, K = 8, 32
CPU = torch.device("cpu")


class FakeTokenizer:
    """Lossless: token v fills its 8x8 patch with red = v/255, green = 1 - v/255, blue = 0."""

    def __init__(self):
        self.encoded = 0

    def encode_indices(self, x):
        assert x.dtype == torch.float32 and x.shape[1:] == (3, 64, 64), "expects float (B, 3, 64, 64)"
        assert x.min() >= 0 and 0.5 < x.max() <= 1, "expects values in [0, 1]"
        assert torch.allclose(x[:, 0] + x[:, 1], torch.ones(())), "colour channels are mixed up"
        self.encoded += len(x)
        return (x[:, 0, ::8, ::8] * 255).round().long()

    def decode_indices(self, idx):
        red = (idx.float() / 255).repeat_interleave(8, 1).repeat_interleave(8, 2)
        return torch.stack([red, 1 - red, torch.zeros_like(red)], 1) * 2 - 1  # raw scale is [-1, 1]


class Spy:
    """Wraps a model and keeps every input it was given."""

    def __init__(self, model):
        self.model, self.max_frames, self.calls = model, model.max_frames, []

    def __call__(self, tokens, actions):
        self.calls.append((tokens.clone(), actions.clone(), torch.is_grad_enabled()))
        return self.model(tokens, actions)


def picture(tokens):
    """(..., 8, 8) tokens -> (..., 64, 64, 3) uint8, what FakeTokenizer decodes them to."""
    red = np.asarray(tokens).repeat(8, -2).repeat(8, -1).astype(np.uint8)
    return np.stack([red, 255 - red, np.zeros_like(red)], -1)


def setup(seed=0):
    torch.manual_seed(seed)
    model = ParallelTokenTransformer(torch.randn(K, 16), d_model=32, n_layers=2, n_heads=2, max_frames=C)
    with torch.no_grad():
        for p in model.parameters():  # the small default init barely reacts to its inputs
            p.mul_(8 if p.ndim > 1 else 1)
    spy = Spy(model.eval())
    tok = FakeTokenizer()
    rng = np.random.default_rng(seed)
    context = rng.integers(0, K, (C, 8, 8))
    return DreamGame(spy, tok, CPU), spy, tok, context, rng.integers(0, 5, C - 1), rng.integers(0, 5, 20)


def test_reset_returns_the_last_real_frame():
    game, spy, _, context, past, _ = setup()
    out = game.reset(picture(context), past)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out, picture(context[-1]))
    assert game.num_imagined == 0 and not spy.calls, "reset must not imagine anything"


def test_first_key_belongs_to_the_last_real_frame():
    game, spy, _, context, past, _ = setup()
    game.reset(picture(context), past)
    game.step(3)
    tokens, actions, _ = spy.calls[0]
    np.testing.assert_array_equal(tokens[0], context)
    np.testing.assert_array_equal(actions[0], [*past, 3])


def test_playing_equals_imagine_parallel():
    """20 steps, so the real frames are long gone: the same actions must give the same frames."""
    game, spy, _, context, past, keys = setup()
    acts = torch.from_numpy(np.concatenate([past, keys]))[None]
    want = imagine_parallel(spy.model, torch.from_numpy(context)[None], acts)[0]
    assert len({w.numpy().tobytes() for w in want}) > 5, "test setup: the model should not get stuck"
    game.reset(picture(context), past)
    for k, key in enumerate(keys):
        out = game.step(int(key))
        assert out.shape == (64, 64, 3) and out.dtype == np.uint8
        np.testing.assert_array_equal(out, picture(want[k]), err_msg=f"step {k + 1}")
        assert game.num_imagined == k + 1


def test_reads_exactly_c_frames_and_no_gradients():
    game, spy, _, context, past, keys = setup()
    game.reset(picture(context), past)
    for key in keys:
        game.step(int(key))
    for tokens, actions, grad in spy.calls:
        assert tokens.shape == (1, C, 8, 8) and actions.shape == (1, C)
        assert tokens.dtype == actions.dtype == torch.int64
        assert not grad, "run the model without gradients"


def test_tokens_are_fed_back_not_pictures():
    game, _, tok, context, past, keys = setup()
    game.reset(picture(context), past)
    for key in keys:
        game.step(int(key))
    assert tok.encoded == C, "only the real frames go through the encoder"


def test_reset_forgets_the_old_game():
    game, _, _, context, past, keys = setup()
    frames = picture(context)
    game.reset(frames, past)
    first = [game.step(int(k)) for k in keys]
    game.reset(frames, past)
    assert game.num_imagined == 0
    for a, k in zip(first, keys):
        np.testing.assert_array_equal(a, game.step(int(k)))


def test_inputs_are_not_modified():
    game, _, _, context, past, keys = setup()
    frames, f0, p0 = picture(context), picture(context), past.copy()
    game.reset(frames, past)
    for key in keys:
        game.step(int(key))
    np.testing.assert_array_equal(frames, f0)
    np.testing.assert_array_equal(past, p0)


def test_step_before_reset():
    with pytest.raises(RuntimeError):
        setup()[0].step(0)


# ---- random_start ----


def test_random_start_is_a_window_of_a_training_style_episode():
    for s in range(5):
        frames, actions, env = random_start(np.random.default_rng(s))
        rng = np.random.default_rng(s)
        seed, first = START_SEED_OFFSET + int(rng.integers(1_000_000)), int(rng.integers(EPISODE_STEPS - C + 1))
        ep = collect_episode(seed)
        np.testing.assert_array_equal(frames, ep.frames[first : first + C])
        np.testing.assert_array_equal(actions, ep.actions[first : first + C - 1])
        np.testing.assert_allclose(env.state.as_vector(), ep.states[first + C - 1], atol=1e-4)


def test_simulator_carries_on_from_the_last_frame():
    frames, _, env = random_start(np.random.default_rng(0))
    np.testing.assert_array_equal(env.render(), frames[-1])
    want = physics.step(env.state, physics.UP, env.cfg)
    env.step(physics.UP)
    np.testing.assert_allclose(env.state.as_vector(), want.as_vector())
