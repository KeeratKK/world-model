"""Spec for dead-code restarts in worldmodel/models/vq.py. Fails until you implement them.

Setup used throughout: 2-d codes. Code 0 sits at the origin; every other code starts far away
(x = 100 + k), so no cell ever chooses it on its own: those are the dead codes. "Background"
cells sit exactly on code 0 (error 0); "object" cells are near it but not on it (error > 0).
"""

import pytest
import torch

from worldmodel.models.vq import VQVAE, VectorQuantizer

OBJECTS = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [-2.0, 1.0]])  # errors 1, 4, 18, 5


def make_vq(num_codes, dead_after):
    vq = VectorQuantizer(num_codes=num_codes, code_dim=2, dead_after=dead_after)
    with torch.no_grad():
        vq.codebook.weight.zero_()
        vq.codebook.weight[1:, 0] = 100 + torch.arange(num_codes - 1, dtype=torch.float32)
    return vq.train()


def cells(*groups):
    """Stack (n, 2) groups of cell vectors into a z_e of shape (1, 2, 1, N)."""
    flat = torch.cat(groups)
    return flat.t().reshape(1, 2, 1, -1).clone()


def background(n=20):
    return torch.zeros(n, 2)


def rows_changed(vq, before):
    return (vq.codebook.weight.detach() != before).any(1).nonzero().flatten().tolist()


# --- defaults and bookkeeping ---


def test_restarts_are_off_by_default():
    assert VectorQuantizer().dead_after == 0
    assert VQVAE(num_codes=16, latent_dim=8, base_channels=8).quantizer.dead_after == 0
    assert VQVAE(num_codes=16, latent_dim=8, base_channels=8, dead_after=5).quantizer.dead_after == 5


def test_usage_record_is_a_long_buffer_not_a_parameter():
    vq = VectorQuantizer(num_codes=7, code_dim=3, dead_after=10)
    assert "steps_since_used" in dict(vq.named_buffers())
    assert "steps_since_used" in vq.state_dict()
    assert all("steps_since_used" not in n for n, _ in vq.named_parameters())
    assert vq.steps_since_used.dtype == torch.long and vq.steps_since_used.shape == (7,)
    assert (vq.steps_since_used == 0).all()
    assert vq.allow_restarts is True and vq.last_restarts == 0


def test_usage_record_counts_steps_since_each_code_was_chosen():
    vq = make_vq(num_codes=5, dead_after=100)
    vq(cells(background()))
    assert vq.steps_since_used.tolist() == [0, 1, 1, 1, 1]
    vq(cells(background()))
    assert vq.steps_since_used.tolist() == [0, 2, 2, 2, 2]


def test_nothing_happens_in_eval_mode():
    vq = make_vq(num_codes=5, dead_after=1).eval()
    before = vq.codebook.weight.detach().clone()
    for _ in range(3):
        vq(cells(background(), OBJECTS))
    assert (vq.steps_since_used == 0).all()
    assert rows_changed(vq, before) == []


def test_nothing_happens_when_restarts_are_off():
    vq = make_vq(num_codes=5, dead_after=0)
    before = vq.codebook.weight.detach().clone()
    for _ in range(3):
        vq(cells(background(), OBJECTS))
    assert rows_changed(vq, before) == [] and vq.last_restarts == 0


# --- when and where codes restart ---


def test_a_code_restarts_once_unused_for_dead_after_steps():
    vq = make_vq(num_codes=5, dead_after=3)
    before = vq.codebook.weight.detach().clone()
    for _ in range(2):
        vq(cells(background(), OBJECTS))
        assert vq.last_restarts == 0 and rows_changed(vq, before) == []
    vq(cells(background(), OBJECTS))  # third unused step: dead now
    assert vq.last_restarts == 4


def test_restarted_codes_land_exactly_on_badly_served_cells_never_on_background():
    """4 dead codes, 20 zero-error background cells and 4 object cells: all 4 go to the objects."""
    vq = make_vq(num_codes=5, dead_after=1)
    before = vq.codebook.weight.detach().clone()
    vq(cells(background(), OBJECTS))
    assert vq.last_restarts == 4
    assert rows_changed(vq, before) == [1, 2, 3, 4], "code 0 is in use and must not move"
    new = {tuple(r) for r in vq.codebook.weight.detach()[1:].tolist()}
    assert new == {tuple(r) for r in OBJECTS.tolist()}, "each dead code copies a distinct object cell"


def test_only_as_many_restarts_as_cells_with_nonzero_error():
    vq = make_vq(num_codes=10, dead_after=1)  # 9 dead codes, only 2 candidates
    before = vq.codebook.weight.detach().clone()
    vq(cells(background(), OBJECTS[:2]))
    assert vq.last_restarts == 2
    assert len(rows_changed(vq, before)) == 2


def test_restarted_codes_get_a_fresh_usage_record_and_the_rest_keep_counting():
    vq = make_vq(num_codes=10, dead_after=1)
    before = vq.codebook.weight.detach().clone()
    vq(cells(background(), OBJECTS[:2]))
    changed = rows_changed(vq, before)
    record = vq.steps_since_used
    assert all(record[k] == 0 for k in changed)
    assert all(record[k] == 1 for k in range(1, 10) if k not in changed)


def test_sampling_is_proportional_to_the_squared_error():
    """One dead code, two candidates with errors 1 and 9: the far one should win ~90% of the time.

    Uniform sampling would give ~50%, always taking the worst cell would give 100%.
    """
    far = torch.tensor([[3.0, 0.0]])
    wins, trials = 0, 400
    for seed in range(trials):
        torch.manual_seed(seed)
        vq = make_vq(num_codes=2, dead_after=1)
        vq(cells(background(), torch.tensor([[1.0, 0.0]]), far))
        wins += torch.equal(vq.codebook.weight.detach()[1], far[0])
    assert 0.85 < wins / trials < 0.95, f"far cell chosen {wins}/{trials} times"


def test_restarts_are_reproducible_with_a_seed():
    def run():
        torch.manual_seed(123)
        vq = make_vq(num_codes=3, dead_after=1)  # 2 dead codes, 4 candidates: a real choice
        vq(cells(background(), OBJECTS))
        return vq.codebook.weight.detach().clone()

    torch.testing.assert_close(run(), run())


def test_allow_restarts_false_keeps_counting_but_restarts_nothing():
    vq = make_vq(num_codes=5, dead_after=1)
    vq.allow_restarts = False
    before = vq.codebook.weight.detach().clone()
    vq(cells(background(), OBJECTS))
    vq(cells(background(), OBJECTS))
    assert vq.steps_since_used.tolist() == [0, 2, 2, 2, 2]
    assert rows_changed(vq, before) == [] and vq.last_restarts == 0


# --- interaction with the forward pass and autograd ---


def test_a_restart_takes_effect_on_the_next_call():
    vq = make_vq(num_codes=5, dead_after=1)
    z = cells(background(), OBJECTS)
    z_q, idx, _ = vq(z)  # restarts happen at the end of this call...
    assert vq.last_restarts == 4
    assert (idx == 0).all(), "...so this call's lookup still used the old codebook"
    torch.testing.assert_close(z_q, torch.zeros_like(z_q))
    _, idx2, _ = vq(z)  # now every object cell has a code sitting exactly on it
    assert (idx2.flatten()[:20] == 0).all() and (idx2.flatten()[20:] != 0).all()


def test_backward_still_works_on_a_step_that_restarted_codes():
    vq = make_vq(num_codes=5, dead_after=1)
    z = cells(background(), OBJECTS).requires_grad_()
    z_q, _, losses = vq(z)
    assert vq.last_restarts == 4
    (z_q.sum() + losses["codebook"] + losses["commitment"]).backward()  # must not raise
    assert z.grad is not None and vq.codebook.weight.grad is not None


def test_usage_record_moves_with_the_model():
    vq = VectorQuantizer(num_codes=7, code_dim=3, dead_after=10)
    restored = VectorQuantizer(num_codes=7, code_dim=3, dead_after=10)
    vq.steps_since_used += 4
    restored.load_state_dict(vq.state_dict())
    assert restored.steps_since_used.tolist() == [4] * 7
