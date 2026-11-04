"""Tests for :mod:`beliefwm.news.load`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from beliefwm.data.catalog import get_dataset
from beliefwm.news.load import load_news
from beliefwm.population.series import build_series

DAY = 86400


def test_feed_is_windowed_like_the_series(tmp_path: Path) -> None:
    spec = get_dataset("ukpolitics")
    feed = spec.news_feed("coling")
    path = tmp_path / feed.path
    path.parent.mkdir(parents=True)
    row = {"url": "a", "time": "1970-01-02T06:00:00+00:00", "direction": 1.0, "attention": 2.0}
    path.write_text(json.dumps(row) + "\n")
    times = np.repeat(np.arange(3) * DAY, 40)
    users = np.tile(np.arange(40), 3)
    series = build_series(times, users, np.zeros(times.size), DAY, min_users=30)
    news = load_news(spec, "coling", series, root=tmp_path)
    assert news.mass.tolist() == pytest.approx([0.0, np.log(2.0), 0.0])
    with pytest.raises(KeyError, match="no news feed"):
        load_news(spec, "missing", series, root=tmp_path)
