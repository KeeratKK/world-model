"""Spec for worldmodel/data/normalize.py. Fails until you implement it."""

import torch

from worldmodel.data.normalize import STD_EPS, Normalizer


def fake_states(n=6, t=50, seed=0):
    """Random-walk states with very different scales per dimension, like the real ones."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([30.0, 30.0, 2.0, 2.0, 30.0, 30.0, 1.0, 1.0])
    steps = torch.randn(n, t + 1, 8, generator=g) * scale * 0.1
    return 32.0 + steps.cumsum(dim=1)


def test_stats_have_one_value_per_dimension():
    norm = Normalizer.fit(fake_states())
    for stat in [norm.state_mean, norm.state_std, norm.delta_mean, norm.delta_std]:
        assert stat.shape == (8,)


def test_normalized_train_states_are_standardized():
    states = fake_states()
    z = Normalizer.fit(states).norm_state(states)
    torch.testing.assert_close(z.mean(dim=(0, 1)), torch.zeros(8), atol=1e-4, rtol=0)
    torch.testing.assert_close(z.std(dim=(0, 1)), torch.ones(8), atol=1e-4, rtol=0)


def test_normalized_train_deltas_are_standardized():
    states = fake_states()
    norm = Normalizer.fit(states)
    z = norm.norm_delta(states[:, 1:] - states[:, :-1])
    torch.testing.assert_close(z.mean(dim=(0, 1)), torch.zeros(8), atol=1e-4, rtol=0)
    torch.testing.assert_close(z.std(dim=(0, 1)), torch.ones(8), atol=1e-4, rtol=0)


def test_deltas_never_cross_episode_boundaries():
    """Each episode is constant in time but episodes differ, so every true delta is 0.

    Flattening episodes together before differencing would invent big fake deltas between the end of
    one episode and the start of the next.
    """
    states = torch.arange(4, dtype=torch.float32)[:, None, None].expand(4, 10, 8) * 10.0
    norm = Normalizer.fit(states)
    torch.testing.assert_close(norm.delta_mean, torch.zeros(8))
    torch.testing.assert_close(norm.delta_std, torch.full((8,), STD_EPS))  # clamped, not 0


def test_constant_dimension_does_not_produce_nan():
    states = fake_states()
    states[..., 3] = 5.0  # this dimension never changes
    norm = Normalizer.fit(states)
    assert torch.isfinite(norm.norm_state(states)).all()
    assert torch.isfinite(norm.norm_delta(states[:, 1:] - states[:, :-1])).all()


def test_denorm_inverts_norm_and_broadcasts_over_any_leading_shape():
    norm = Normalizer.fit(fake_states())
    for shape in [(8,), (5, 8), (2, 3, 8)]:
        x = torch.randn(shape) * 10
        torch.testing.assert_close(norm.denorm_state(norm.norm_state(x)), x)
        torch.testing.assert_close(norm.denorm_delta(norm.norm_delta(x)), x)


def test_state_and_delta_stats_are_separate():
    """Deltas are much smaller than states; using the state stats for deltas is a classic bug."""
    norm = Normalizer.fit(fake_states())
    assert (norm.delta_std < norm.state_std).all()
    d = torch.ones(8)
    assert not torch.allclose(norm.norm_delta(d), norm.norm_state(d))


def test_state_dict_roundtrip():
    norm = Normalizer.fit(fake_states())
    back = Normalizer.from_state_dict(norm.state_dict())
    x = torch.randn(3, 8)
    torch.testing.assert_close(back.norm_state(x), norm.norm_state(x))
    torch.testing.assert_close(back.norm_delta(x), norm.norm_delta(x))
