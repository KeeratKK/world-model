"""Spec for `pool_train_step` in worldmodel/training/token_losses.py. Fails until you implement it."""

import pytest
import torch
from torch import nn

from worldmodel.models.token_transformer import TokenTransformer
from worldmodel.training.token_losses import masked_corruption_loss, pool_train_step

K, F, BS, SPP, PHASES = 16, 5, 4, 10, 2


class FakePool:
    """Same interface as CorruptionPool; records every load and every requested slice."""

    phases, steps_per_phase, batch_size = PHASES, SPP, BS

    def __init__(self):
        self.phase, self.loads, self.rows = None, [], []
        g = torch.Generator().manual_seed(0)
        n = SPP * BS
        self.tokens = torch.randint(K, (PHASES, n, F, 8, 8), generator=g)
        self.m = torch.randint(0, F - 1, (PHASES, n), generator=g)
        self.actions = torch.randint(5, (PHASES, n, F - 1), generator=g)

    def load(self, phase, model):
        assert isinstance(model, nn.Module)
        self.loads.append(phase)
        self.phase = phase

    def batch(self, rows):
        assert self.phase is not None, "batch() before load()"
        assert 0 <= rows.start < rows.stop <= SPP * BS, f"rows {rows} outside the phase"
        self.rows.append((self.phase, rows.start, rows.stop))
        t = self.tokens[self.phase][rows]
        return t, (t + 1) % K, self.m[self.phase][rows], self.actions[self.phase][rows], None


def make(dropout=0.0, seed=0):
    torch.manual_seed(seed)
    model = TokenTransformer(torch.randn(K, 4), d_model=32, n_layers=1, n_heads=4, dropout=dropout, max_frames=F)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def test_every_row_of_every_phase_once_in_order_and_each_phase_loaded_once():
    model, opt = make()
    pool = FakePool()
    for step in range(1, PHASES * SPP + 1):
        pool_train_step(model, opt, pool, step)
    assert pool.loads == [0, 1]
    assert pool.rows == [(p, i * BS, (i + 1) * BS) for p in range(PHASES) for i in range(SPP)]


def test_starting_in_a_later_phase_loads_that_phase():
    model, opt = make()
    pool = FakePool()
    pool_train_step(model, opt, pool, SPP + 3)
    assert pool.loads == [1] and pool.rows == [(1, 2 * BS, 3 * BS)]


@pytest.mark.parametrize("corrupt_inputs", [True, False])
def test_one_plain_gradient_step_on_masked_corruption_loss(corrupt_inputs):
    model, opt = make()
    ref, ref_opt = make()
    pool, ref_pool = FakePool(), FakePool()
    ref_pool.phase = 0
    for step in (1, 2):  # two steps: gradients must not pile up
        loss = pool_train_step(model, opt, pool, step, corrupt_inputs=corrupt_inputs)
        t, r, m, a, _ = ref_pool.batch(slice((step - 1) * BS, step * BS))
        ref_loss, _ = masked_corruption_loss(ref, t, r, m, a, corrupt_inputs)
        ref_opt.zero_grad()
        ref_loss.backward()
        ref_opt.step()
        assert type(loss) is float and loss == pytest.approx(ref_loss.item(), rel=1e-5)
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p, q)


def test_trains_in_training_mode_even_right_after_validation():
    model, opt = make(dropout=0.1)
    seen = []
    model.register_forward_hook(lambda mod, i, o: seen.append(mod.training))
    model.eval()
    pool_train_step(model, opt, FakePool(), 1)
    assert seen == [True]
