"""Tests for :mod:`beliefwm.loss.anticollapse`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import (
    TargetConfig,
    expected_zero_fraction,
    rdmreg,
    rectified_moments,
    sample_generalized_gaussian,
    unit_variance_scale,
)


@pytest.mark.parametrize(("p", "shift"), [(1.0, 0.0), (2.0, 0.0), (1.5, 0.5), (1.0, -0.3)])
def test_target_scale_gives_unit_variance(p: float, shift: float) -> None:
    sigma = unit_variance_scale(p, shift)
    assert rectified_moments(p, shift, sigma)[1] == pytest.approx(1.0, abs=1e-8)
    draws = np.maximum(sample_generalized_gaussian((200_000,), p, shift, sigma, _rng()), 0.0)
    assert draws.var() == pytest.approx(1.0, abs=0.03)
    assert np.mean(draws == 0.0) == pytest.approx(expected_zero_fraction(p, shift), abs=0.01)


def test_centred_target_is_half_zeros() -> None:
    assert expected_zero_fraction(1.0, 0.0) == pytest.approx(0.5)
    assert expected_zero_fraction(1.0, 1.0) < 0.5


def test_constant_encoder_is_penalised_more_than_a_target_like_one() -> None:
    config = TargetConfig()
    sigma = unit_variance_scale(config.shape, config.mean_shift)
    like_target = np.maximum(sample_generalized_gaussian((2000, 4), 1.0, 0.0, sigma, _rng(1)), 0)
    spread = rdmreg(torch.tensor(like_target, dtype=torch.float32), config, _gen(), _rng())
    constant = rdmreg(torch.full((2000, 4), 0.5), config, _gen(), _rng())
    assert float(constant) > 10 * float(spread)


def test_rdmreg_is_reproducible_and_differentiable() -> None:
    beliefs = torch.rand(100, 4, requires_grad=True)
    first = rdmreg(beliefs, TargetConfig(), _gen(), _rng())
    again = rdmreg(beliefs, TargetConfig(), _gen(), _rng())
    assert float(first.detach()) == float(again.detach())
    torch.autograd.backward(first)
    assert beliefs.grad is not None


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)
