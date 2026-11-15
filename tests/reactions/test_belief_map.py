from __future__ import annotations

import numpy as np
import pytest
import torch

from beliefwm.reactions.belief_map import (
    BeliefMap,
    BeliefMapConfig,
    balanced_assignment,
    user_beliefs,
)
from beliefwm.reactions.fit import FitConfig, fit_belief_map, prepare_embeddings
from beliefwm.reactions.sampling import EndorsementSampler


def test_balanced_assignment_evens_out_the_prototypes() -> None:
    torch.manual_seed(0)
    scores = torch.randn(256, 4)
    scores[:, 0] += 2.0  # one prototype attracts most users
    plain = torch.softmax(scores / 0.5, dim=1).sum(dim=0)
    plan = balanced_assignment(scores, sharpening=0.5)
    assert torch.allclose(plan.sum(dim=1), torch.ones(256), atol=1e-5)
    assert plain.max() / plain.min() > 5.0
    assert plan.sum(dim=0).max() / plan.sum(dim=0).min() < 1.5


def test_loss_is_a_scalar_with_gradients_on_encoder_and_prototypes_only() -> None:
    model = BeliefMap(BeliefMapConfig(input_dim=8, prototypes=4, hidden=16))
    loss = model.loss(torch.randn(12, 3, 8), torch.randn(12, 3, 8))
    torch.autograd.backward(loss)
    assert loss.ndim == 0
    assert model.prototypes.grad is not None
    assert all(parameter.grad is None for parameter in model.target_encoder.parameters())


def test_update_target_moves_the_target_encoder_toward_the_encoder() -> None:
    model = BeliefMap(BeliefMapConfig(input_dim=8, hidden=16, momentum=0.5))
    with torch.no_grad():
        for parameter in model.encoder.parameters():
            parameter.add_(1.0)
    model.update_target()
    fast = next(iter(model.encoder.parameters()))
    slow = next(iter(model.target_encoder.parameters()))
    assert torch.allclose(fast - slow, torch.full_like(fast, 0.5), atol=1e-6)


def test_user_beliefs_average_the_items_behind_each_users_events() -> None:
    items = torch.tensor([[0.0, 0.0], [2.0, 4.0], [10.0, 10.0]])
    beliefs, counts = user_beliefs(
        items, torch.tensor([0, 0, 2]), torch.tensor([0, 1, 2]), num_users=3
    )
    assert beliefs.tolist() == [[1.0, 2.0], [0.0, 0.0], [10.0, 10.0]]
    assert counts.tolist() == [2.0, 0.0, 1.0]


def test_sampler_keeps_context_and_target_disjoint() -> None:
    user = np.repeat(np.arange(5), 8)
    item = np.arange(40)
    sampler = EndorsementSampler(user, item, num_users=5, min_items=6)
    for _ in range(30):
        context, target = sampler.sample(batch_users=5, set_size=4)
        assert context.shape == target.shape == (5, 4)
        for row in range(5):
            assert not set(context[row]) & set(target[row])
            assert len({int(i) // 8 for i in (*context[row], *target[row])}) == 1


def test_sampler_refuses_users_with_too_few_items() -> None:
    with pytest.raises(ValueError, match="no user has"):
        EndorsementSampler(np.array([0, 0, 1]), np.array([0, 1, 2]), num_users=2, min_items=6)


def test_fit_separates_two_camps_that_endorse_different_content() -> None:
    generator = torch.Generator().manual_seed(0)
    camp_of_item = torch.arange(400) % 2
    direction = torch.zeros(16)
    direction[0] = 1.0
    raw = (
        torch.randn(400, 16, generator=generator)
        + 2.0 * (camp_of_item[:, None] * 2 - 1) * direction
    )
    embeddings = prepare_embeddings(raw, raw.mean(dim=0))
    rng = np.random.default_rng(0)
    users, items = [], []
    for user in range(200):
        pool = np.flatnonzero(camp_of_item.numpy() == user % 2)
        users.extend([user] * 10)
        items.extend(rng.choice(pool, 10, replace=False).tolist())
    event_user, event_item = np.array(users), np.array(items)
    sampler = EndorsementSampler(event_user, event_item, num_users=200)
    config = BeliefMapConfig(input_dim=16, hidden=32, prototypes=4)
    model = fit_belief_map(embeddings, sampler, config, FitConfig(steps=300, batch_users=128))
    with torch.no_grad():
        beliefs, _ = user_beliefs(
            model.encode(embeddings),
            torch.from_numpy(event_user),
            torch.from_numpy(event_item),
            200,
        )
    centered = beliefs - beliefs.mean(dim=0)
    axis = torch.linalg.svd(centered, full_matrices=False).Vh[0]
    side = (centered @ axis) > 0
    camp = torch.arange(200) % 2 == 1
    agreement = (side == camp).float().mean().item()
    assert max(agreement, 1.0 - agreement) > 0.95


def test_sampler_in_time_order_puts_the_earlier_items_in_the_context() -> None:
    user = np.repeat(np.arange(3), 10)
    item = np.arange(30)
    time = np.tile(np.arange(10)[::-1], 3)  # a user's items run back in time
    sampler = EndorsementSampler(user, item, num_users=3, min_items=6, event_time=time)
    for _ in range(30):
        context, target = sampler.sample(3, 8)
        assert (time[context] < 5).all() and (time[target] >= 5).all()
