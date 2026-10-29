"""Tests for :mod:`beliefwm.module.encoder`."""

from __future__ import annotations

import torch

from beliefwm.module.encoder import BeliefEncoder, EncoderConfig


def test_shape_and_non_negative_output() -> None:
    torch.manual_seed(0)
    encoder = BeliefEncoder(EncoderConfig(input_dim=8, hidden=6, belief_dim=4))
    beliefs = encoder(torch.randn(20, 8))
    assert beliefs.shape == (20, 4)
    assert bool((beliefs >= 0).all())


def test_output_bias_starts_every_dimension_alive() -> None:
    encoder = BeliefEncoder(EncoderConfig(input_dim=8, hidden=6, belief_dim=4))
    output = encoder.net[-1]
    assert isinstance(output, torch.nn.Linear)
    assert torch.equal(output.bias, torch.full((4,), 0.1))


def test_gradient_reaches_the_input_layer() -> None:
    encoder = BeliefEncoder(EncoderConfig(input_dim=8, hidden=6, belief_dim=4))
    encoder(torch.randn(10, 8)).sum().backward()
    first = encoder.net[0]
    assert isinstance(first, torch.nn.Linear)
    assert first.weight.grad is not None
    assert float(first.weight.grad.abs().sum()) > 0
