"""worldmodel/data/corruption.py: the training plan and the replacement frames."""

import numpy as np
import pytest
import torch

from worldmodel.data import corruption as c
from worldmodel.env.physics import PhysicsConfig, State
from worldmodel.env.render import BALL_COLOR, render
from worldmodel.models.token_transformer import TokenTransformer


def test_plan_is_reproducible_without_repeats_and_in_range():
    a, b = c.make_plan(300, 200, 30000, 3), c.make_plan(300, 200, 30000, 3)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert len(set(zip(a["episode"], a["start"]))) == 30000
    assert a["start"].min() == 0 and a["start"].max() == 192  # frames 192..200 is the last window
    with pytest.raises(ValueError):
        c.make_plan(1, 10, 4, 0)


def test_plan_proportions_and_m():
    p = c.make_plan(300, 200, 50000, 0)
    np.testing.assert_allclose(np.bincount(p["kind"]) / 50000, c.KIND_PROBS, atol=0.01)
    assert (p["m"][p["kind"] == c.CLEAN] == 0).all()
    for kind, probs in ((c.GENERATED, [0.2] * 5), (c.DELETED, c.DELETE_PROBS)):
        m = p["m"][p["kind"] == kind]
        np.testing.assert_allclose(np.bincount(m, minlength=6)[1:] / len(m), probs, atol=0.03)


def test_ball_free_frames_equal_the_real_frame_minus_the_ball():
    cfg = PhysicsConfig()
    s = np.array([[20, 30, 0, 0, 45, 40, 0, 0], [30, 30, 0, 0, 38, 34, 0, 0]], np.float32)
    out = c.ball_free_frames(s, cfg)
    for i in range(2):
        real = render(State(s[i, :2], s[i, 2:4], s[i, 4:6], s[i, 6:]), cfg).transpose(2, 0, 1)
        ball = (real == np.array(BALL_COLOR)[:, None, None]).all(0)
        assert ball.any() and not (out[i] == np.array(BALL_COLOR)[:, None, None]).all(0).any()
        assert np.array_equal(out[i][:, ~ball], real[:, ~ball])


class FakeTokenizer:
    def encode_indices(self, x):
        self.seen = x
        return torch.full((len(x), 8, 8), 15)


def test_replacements_fill_exactly_the_corrupted_slots():
    K, E, T = 16, 4, 20
    rng = np.random.default_rng(0)
    tokens, actions = rng.integers(0, 15, (E, T + 1, 8, 8)), rng.integers(0, 5, (E, T))
    states = rng.uniform(10, 50, (E, T + 1, 8)).astype(np.float32)
    torch.manual_seed(0)
    model = TokenTransformer(torch.randn(K, 4), d_model=32, n_layers=1, n_heads=4, max_frames=9).eval()
    plan = c.make_plan(E, T, 30, 1)
    out = c.build_replacements(plan, tokens, actions, states, model, FakeTokenizer(), PhysicsConfig(), "cpu", batch=4)
    true, acts = c.gather_windows(tokens, actions, plan["episode"], plan["start"])
    assert set(plan["kind"]) == {0, 1, 2}
    for i in range(30):
        m, kind = plan["m"][i], plan["kind"][i]
        assert np.array_equal(out[i, : 5 - m], true[i, 3 : 8 - m]), "older frames stay true"
        if kind == c.DELETED:
            assert (out[i, 5 - m :] == 15).all()
        if kind == c.GENERATED:
            x, a = torch.from_numpy(true[i : i + 1]), torch.from_numpy(acts[i : i + 1])
            assert np.array_equal(out[i, 5 - m :], c.generated_frames(model, x, a, int(m))[0].numpy())
    with pytest.raises(ValueError):
        c.build_replacements(plan, tokens, actions, states, model.train(), FakeTokenizer(), PhysicsConfig(), "cpu")


def test_full_window_lines_the_slots_up_with_frames_3_to_7():
    tokens = torch.zeros(2, 9, 8, 8, dtype=torch.long)
    repl = torch.arange(1, 6)[None, :, None, None].expand(2, 5, 8, 8).to(torch.uint16)
    out = c.full_window(tokens, repl)
    assert out[0, :, 0, 0].tolist() == [0, 0, 0, 1, 2, 3, 4, 5, 0] and out.dtype == torch.long
    assert (tokens == 0).all()


def small_pool(make_replacements):
    rng = np.random.default_rng(0)
    tokens = torch.from_numpy(rng.integers(0, 16, (6, 21, 8, 8)))
    actions = torch.from_numpy(rng.integers(0, 5, (6, 20)))
    return c.CorruptionPool(tokens, actions, steps=8, batch_size=5, phases=2, seed=0, make_replacements=make_replacements)


def test_pool_batches_follow_the_plan_and_the_control_gets_the_same_windows():
    calls = []

    def make(phase, plan, model):
        calls.append((phase, model.training))
        return np.full((len(plan["m"]), 5, 8, 8), 300 + phase, np.uint16)

    model = torch.nn.Linear(1, 1).train()
    pool, control = small_pool(make), small_pool(None)
    with pytest.raises(RuntimeError):
        pool.batch(slice(0, 5))
    for phase in range(2):
        pool.load(phase, model)
        control.load(phase, model)
        assert pool.phase == phase
        rows = slice(5, 10)
        t, r, m, a = pool.batch(rows)
        ct, _, cm, ca = control.batch(rows)
        assert torch.equal(t, ct) and torch.equal(m, cm) and torch.equal(a, ca)
        for i in range(5):
            j = phase * 20 + 5 + i
            e, s = pool.plan["episode"][j], pool.plan["start"][j]
            assert torch.equal(t[i], pool.tokens[e, s : s + 9]) and torch.equal(a[i], pool.actions[e, s : s + 8])
            assert m[i] == pool.plan["m"][j]
        assert (r[:, 3:8] == 300 + phase).all() and torch.equal(r[:, :3], t[:, :3]) and torch.equal(r[:, 8], t[:, 8])
        with pytest.raises(IndexError):
            pool.batch(slice(18, 23))
    assert calls == [(0, False), (1, False)] and model.training, "generated in eval mode, mode restored"


def test_ball_loss_rates():
    from worldmodel.eval.token_rollout import ball_loss_rates

    pred = np.zeros((4, 6, 8))
    pred[1, 3:, 4:6] = np.nan  # lost for good
    pred[2, 2:4, 4:6] = np.nan  # lost, then back
    pred[3, 5, 4:6] = np.nan  # lost at the last step: no chance to recover, so not counted there
    assert ball_loss_rates(pred) == {"vanish": 0.75, "recover": 0.5}
    assert ball_loss_rates(pred[:1])["vanish"] == 0 and np.isnan(ball_loss_rates(pred[:1])["recover"])
