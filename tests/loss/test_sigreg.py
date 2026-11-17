"""SIGReg is small for a standard Gaussian batch and large for a collapsed or stretched one."""

from __future__ import annotations

import torch

from beliefwm.loss.sigreg import sigreg


def value(batch: torch.Tensor) -> float:
    return float(sigreg(batch, torch.Generator().manual_seed(0)))


def test_gaussian_is_near_zero_and_collapse_is_not() -> None:
    gaussian = torch.randn(4096, 8, generator=torch.Generator().manual_seed(1))
    assert value(gaussian) < 3.0
    assert value(torch.zeros(4096, 8)) > 100 * value(gaussian)
    assert value(3.0 * gaussian) > 20 * value(gaussian)


def test_one_used_direction_is_penalised() -> None:
    gaussian = torch.randn(4096, 8, generator=torch.Generator().manual_seed(2))
    flat = gaussian.clone()
    flat[:, 1:] = 0.0
    assert value(flat) > 20 * value(gaussian)


def test_gradient_reaches_the_batch() -> None:
    batch = torch.zeros(256, 4, requires_grad=True)
    sigreg(batch + 0.1 * torch.randn(256, 4), torch.Generator().manual_seed(0)).backward()
    assert batch.grad is not None and bool(batch.grad.abs().sum() > 0)
