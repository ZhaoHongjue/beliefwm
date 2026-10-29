"""Tests for :mod:`beliefwm.loss.user_consistency`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.loss.user_consistency import user_consistency
from beliefwm.module.pooling import user_means

# Four users in two windows, two posts each.
POST_USER = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
USER_WINDOW = torch.tensor([0, 0, 1, 1])
CENTRES = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])


def _ratio(beliefs: torch.Tensor) -> float:
    users = user_means(beliefs, POST_USER, 4)
    return float(user_consistency(beliefs, POST_USER, users, USER_WINDOW, 2))


def test_users_who_always_agree_with_themselves_score_zero() -> None:
    assert _ratio(CENTRES[POST_USER]) == pytest.approx(0.0)


def test_scattered_posts_score_higher() -> None:
    jitter = torch.tensor([[0.5, 0.0], [-0.5, 0.0]]).repeat(4, 1)
    tight = CENTRES[POST_USER] + 0.2 * jitter
    loose = CENTRES[POST_USER] + jitter
    assert 0 < _ratio(tight) < _ratio(loose)


def test_known_value() -> None:
    # Each user's two posts sit 1 apart: within = 4 * (2 * 0.25) / 4 = 0.5.
    # Users sit 1 from their window's mean: across = 1. Ratio 0.5.
    jitter = torch.tensor([[0.5, 0.0], [-0.5, 0.0]]).repeat(4, 1)
    assert _ratio(CENTRES[POST_USER] + jitter) == pytest.approx(0.5, abs=1e-5)


def test_zero_when_nobody_posts_twice() -> None:
    beliefs = CENTRES.clone()
    loss = user_consistency(beliefs, torch.arange(4), beliefs, USER_WINDOW, 2)
    assert float(loss) == 0.0
