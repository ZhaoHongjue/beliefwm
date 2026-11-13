from __future__ import annotations

import numpy as np
import pytest
import torch

from beliefwm.reactions.activation import (
    activation_test,
    candidates,
    features,
    fit_logistic,
    regions,
    surge,
)


def _crowd(*, by_region: bool, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """600 users in 2 regions over 80 days; a slow wave lifts everyone or each region in turn."""
    rng = np.random.default_rng(seed)
    region = np.arange(600) % 2
    user, day = [], []
    for t in range(80):
        wave = np.sin(t / 4.0)
        lift = np.where(region == 0, wave, -wave) if by_region else np.full(600, wave)
        speaks = rng.random(600) < 1 / (1 + np.exp(1.0 - 1.5 * lift))
        user.append(np.flatnonzero(speaks))
        day.append(np.full(int(speaks.sum()), t))
    return np.concatenate(user), np.concatenate(day), region


def test_surge_is_zero_for_a_flat_series_and_positive_on_a_jump() -> None:
    above = surge(np.array([10.0, 10.0, 10.0, 100.0]), memory=3)
    assert above[:3].tolist() == [0.0, 0.0, 0.0]
    assert above[3] == pytest.approx(np.log(101 / 11))


def test_candidates_follow_users_for_memory_days() -> None:
    user, day = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 5])
    rows = candidates(user, day, np.array([0, 1]), memory=3)
    seen = {(int(d), int(r)) for d, r in zip(rows.day, rows.region, strict=True)}
    assert seen == {(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)}
    first = (rows.day == 0) & (rows.region == 0)
    assert rows.active_next[first].tolist() == [True]
    assert rows.history[first, 0].tolist() == [1.0]


def test_features_reject_an_unknown_variant() -> None:
    rows = candidates(np.array([0, 0]), np.array([0, 1]), np.array([0]), memory=3)
    with pytest.raises(ValueError, match="unknown variant"):
        features(rows, "nonsense", 1)


def test_fit_logistic_recovers_a_slope() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4000, 1, generator=generator)
    y = (torch.rand(4000, generator=generator) < torch.sigmoid(2.0 * x[:, 0] - 0.5)).float()
    weights = fit_logistic(x, y, l2=0.0)
    assert weights[0].item() == pytest.approx(2.0, abs=0.2)
    assert weights[1].item() == pytest.approx(-0.5, abs=0.2)


def test_a_common_wave_needs_only_the_total_surge() -> None:
    user, day, region = _crowd(by_region=False)
    losses = activation_test(candidates(user, day, region), cut_day=50, num_regions=2)
    assert losses["total surge"] < losses["history"] - 0.01
    assert abs(losses["region surge"] - losses["total surge"]) < 0.005


def test_a_region_wave_needs_the_region_surge() -> None:
    user, day, region = _crowd(by_region=True)
    losses = activation_test(candidates(user, day, region), cut_day=50, num_regions=2)
    assert losses["region surge"] < losses["total surge"] - 0.01


def test_regions_separate_two_clear_groups() -> None:
    rng = np.random.default_rng(0)
    points = np.concatenate([rng.normal(-5, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))])
    label = regions(points, 2)
    assert len(set(label[:50].tolist())) == 1
    assert label[0] != label[99]
