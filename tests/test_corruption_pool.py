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
        t, r, m, a, depth = pool.batch(rows)
        ct, _, cm, ca, _ = control.batch(rows)
        assert depth is None, "no labels without depth_mix"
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


# ---- depth mix (D50) ----------------------------------------------------------------------------


def test_depth_mix_keeps_the_windows_and_converts_the_agreed_shares():
    n = 200000
    old, p = c.make_plan(2000, 200, n, 0), c.make_plan(2000, 200, n, 0, depth_mix=True)
    for k in ("episode", "start", "kind"):
        assert np.array_equal(old[k], p[k]), "same windows and kinds as the earlier runs"
    changed = p["m"] != old["m"]
    assert np.array_equal(changed, p["m"] > c.MAX_M) and (p["kind"][changed] == c.GENERATED).all()
    assert (p["start"] >= p["m"])[changed].all(), "8 true frames must exist before the generated ones"
    assert changed.mean() == pytest.approx(0.08, abs=0.005)
    deep = c.deep_labelled(p)
    assert (p["kind"][deep] == c.DELETED).all() and deep.mean() == pytest.approx(0.0375, abs=0.003)
    assert set(p["label_step"][deep]) == set(range(6, 13))
    assert np.array_equal(p["label_step"][~deep], p["m"][~deep] + 1)


def test_depth_labels():
    step = np.array([1, 2, 4, 6, 8, 9, 12, 13])
    want = [[0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1, 2, 3, 0],
            [0, 0, 0, 1, 2, 3, 4, 5, 0],
            [0, 1, 2, 3, 4, 5, 5, 5, 0],
            [1, 2, 3, 4, 5, 5, 5, 5, 0],
            [4, 5, 5, 5, 5, 5, 5, 5, 0],
            [5, 5, 5, 5, 5, 5, 5, 5, 0]]
    assert c.depth_labels(step).tolist() == want
    assert c.depth_labels(torch.from_numpy(step)).tolist() == want


def test_every_corrupted_frame_is_labelled_and_only_deep_windows_label_true_frames():
    p = c.make_plan(300, 200, 30000, 0, depth_mix=True)
    labelled = c.depth_labels(p["label_step"])[:, :8] > 0
    corrupted = np.arange(8)[None] >= 8 - p["m"][:, None]
    assert labelled[corrupted].all()
    assert np.array_equal((labelled & ~corrupted).any(1) & ~c.deep_labelled(p), np.zeros(30000, bool))


def test_depth_5_labels_mostly_sit_on_really_generated_frames():
    """D50: "depth 5" must keep meaning "far off". In deep-labelled windows the agent is exactly right
    whatever the label says, so those windows may hold at most 1/3 of all depth-5 labels."""
    p = c.make_plan(2000, 200, 200000, 0, depth_mix=True)
    fives = (c.depth_labels(p["label_step"]) == 5).sum(1)
    assert 0.25 < fives[c.deep_labelled(p)].sum() / fives.sum() <= 1 / 3


class FakeModel:
    training = False


def test_deep_windows_are_generated_from_the_8_true_frames_before_them(monkeypatch):
    E, T = 3, 40
    tokens = (100 * np.arange(E)[:, None] + np.arange(T + 1))[:, :, None, None] * np.ones((8, 8), int)  # episode, time
    actions = 100 * np.arange(E)[:, None] + np.arange(T)
    seen = []

    def fake_imagine(model, context, acts):
        seen.append((context[:, :, 0, 0], acts))
        H = acts.shape[1] - context.shape[1] + 1
        return 1000 + context[:, -1:] + torch.arange(1, H + 1)[None, :, None, None]  # 1000 + the frame's true code

    monkeypatch.setattr(c, "imagine_transformer", fake_imagine)
    plan = {"episode": np.array([1, 2, 0]), "start": np.array([7, 20, 6]), "kind": np.full(3, c.GENERATED),
            "m": np.array([7, 6, 2])}
    plan["label_step"] = plan["m"] + 1
    out = c.build_replacements(plan, tokens, actions, None, FakeModel(), None, None, "cpu")
    true, _ = c.gather_windows(tokens, actions, plan["episode"], plan["start"])
    assert out.shape == (3, 7, 8, 8)
    for i, m in enumerate(plan["m"]):
        assert np.array_equal(out[i, : 7 - m], true[i, 1 : 8 - m])
        assert np.array_equal(out[i, 7 - m :], 1000 + true[i, 8 - m : 8])
    by_len = {len(a[0]): (x[0].tolist(), a[0].tolist()) for x, a in seen}  # length of the action sequence
    assert by_len[14] == (list(range(100, 108)), list(range(100, 114)))  # m=7, start 7: frames 0..7
    assert by_len[13] == (list(range(214, 222)), list(range(214, 227)))  # m=6, start 20: frames 14..21
    with pytest.raises(ValueError):
        c.deep_context(tokens, actions, plan["episode"], plan["start"], 7)  # one window starts at 6


def test_pool_with_depth_mix_returns_labels_and_seven_slots():
    rng = np.random.default_rng(0)
    tokens, actions = torch.from_numpy(rng.integers(0, 16, (6, 21, 8, 8))), torch.from_numpy(rng.integers(0, 5, (6, 20)))
    pool = c.CorruptionPool(tokens, actions, 8, 5, 2, 0, lambda ph, plan, m: np.full((len(plan["m"]), 7, 8, 8), 9),
                            depth_mix=True)
    pool.load(1, torch.nn.Linear(1, 1))
    t, r, _, _, depth = pool.batch(slice(5, 10))
    assert np.array_equal(depth.numpy(), c.depth_labels(pool.plan["label_step"][25:30]))
    assert (r[:, 1:8] == 9).all() and torch.equal(r[:, [0, 8]], t[:, [0, 8]])


def test_ball_recovery_buckets():
    from worldmodel.eval.token_rollout import ball_recovery_buckets

    pred = np.zeros((7, 51, 8))
    pred[1, 7:9, 4:6] = np.nan  # lost at 7, back at 9
    pred[2, 8:, 4:6] = np.nan  # lost at 8 for good
    pred[3, 12:22, 4:6] = np.nan  # lost at 12, back at 22 = within 10
    pred[4, 13:24, 4:6] = np.nan  # lost at 13, back at 24: one step too late
    pred[5, 41:43, 4:6] = np.nan  # after step 40: not counted
    pred[6, 0, 4:6] = np.nan  # step 0 is the last context frame, not a loss
    assert ball_recovery_buckets(pred) == {"lost_1_7": 1, "back_1_7": 1, "lost_8_12": 2, "back_8_12": 1,
                                           "lost_13_40": 1, "back_13_40": 0}
