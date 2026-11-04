"""Tests for :mod:`beliefwm.news.windows`."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from beliefwm.data.load.news import NewsReaction
from beliefwm.news.windows import window_news

DAY = 86400
STARTS = np.array([0, DAY, 3 * DAY], dtype=np.int64)  # day 2 was dropped


def _at(seconds: int, direction: float, attention: float) -> NewsReaction:
    time = datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    return NewsReaction(url=f"u{seconds}", time=time, direction=direction, attention=attention)


def test_articles_are_weighted_by_attention_above_one() -> None:
    reactions = [_at(10, 1.0, 3.0), _at(20, -1.0, 2.0), _at(DAY + 5, 0.5, 1.0)]
    news = window_news(reactions, STARTS, DAY)
    assert news.pressure[0] == pytest.approx((2.0 - 1.0) / 3.0)
    assert news.mass[0] == pytest.approx(math.log(4.0))
    assert news.pressure[1] == 0.0 and news.mass[1] == 0.0  # attention 1 weighs nothing


def test_articles_outside_windows_or_unrated_are_dropped() -> None:
    reactions = [_at(2 * DAY + 5, 1.0, 5.0), _at(-5, 1.0, 5.0), _at(10, math.nan, 5.0)]
    news = window_news(reactions, STARTS, DAY)
    assert news.mass.tolist() == [0.0, 0.0, 0.0]
