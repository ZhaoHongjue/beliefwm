"""Tests for :mod:`beliefwm.news.volume`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.news.volume import (
    DAY,
    VolumeInputs,
    calendar,
    fit_gated_volume_head,
    fit_volume_head,
    volume_inputs,
)


def test_calendar_phases() -> None:
    phase = calendar(np.array([0, DAY // 4], dtype=np.int64))
    assert phase[0, :2].tolist() == pytest.approx([0.0, 1.0])
    assert phase[1, :2].tolist() == pytest.approx([1.0, 0.0], abs=1e-12)


def test_volume_inputs_read_the_surge() -> None:
    users = np.array([10, 20, 40], dtype=np.int64)
    starts = np.array([0, DAY, 2 * DAY], dtype=np.int64)
    actions = np.array([[0, 0.5, 0], [0, 1.5, 0], [0, 0, 0]], dtype=np.float32)
    inputs = volume_inputs(users, starts, actions, np.array([0, 1]))
    assert inputs.next_log_users.tolist() == pytest.approx(np.log([20, 40]).tolist())
    assert inputs.surge.tolist() == [0.5, 1.5]
    assert volume_inputs(users, starts, None, np.array([0])).surge.tolist() == [0.0]


def _driven(news_push: float, count: int = 60, seed: int = 0) -> VolumeInputs:
    rng = np.random.default_rng(seed)
    surge = rng.normal(size=count)
    log_users = 5.0 + 0.1 * rng.normal(size=count)
    next_log_users = log_users + news_push * surge + 0.05 * rng.normal(size=count)
    phase = calendar(np.arange(count, dtype=np.int64) * int(DAY))
    return VolumeInputs(log_users, next_log_users, phase, surge)


def test_volume_head_recovers_the_news_push() -> None:
    head = fit_volume_head(_driven(0.5))
    assert head.coefficients[-1] == pytest.approx(0.5, abs=0.05)
    assert head.news_open


@pytest.mark.parametrize(("push", "is_open"), [(0.5, True), (0.0, False), (-0.5, False)])
def test_gate_keeps_only_a_positive_validated_push(push: float, is_open: bool) -> None:
    head = fit_gated_volume_head(_driven(push))
    assert head.news_open is is_open
    if not is_open:
        assert head.coefficients[-1] == 0.0


def test_gate_stays_closed_on_short_blocks() -> None:
    inputs = _driven(0.5, count=20)
    assert not fit_gated_volume_head(inputs).news_open
