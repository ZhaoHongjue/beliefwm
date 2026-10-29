"""Tests for :mod:`beliefwm.data.load.windows`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.data.load.windows import iter_windows, parse_duration


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30s", 30), ("5m", 300), ("12h", 43200), ("1d", 86400), ("1W", 604800), (" 2 h ", 7200)],
)
def test_parse_duration(text: str, seconds: int) -> None:
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "h", "1y", "1.5h", "0h", "-1h"])
def test_parse_duration_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="invalid duration"):
        parse_duration(text)


def test_windows_group_rows_oldest_first_and_skip_empty() -> None:
    times = np.array([250, 100, 130, 199, 100], dtype=np.int64)
    windows = list(iter_windows(times, 50))
    assert [(w.index, w.start, w.end) for w in windows] == [
        (0, 100, 150),
        (1, 150, 200),
        (3, 250, 300),
    ]
    assert [w.rows.tolist() for w in windows] == [[1, 2, 4], [3], [0]]
    assert [w.count for w in windows] == [3, 1, 1]


def test_windows_with_origin_and_duration() -> None:
    times = np.array([86400 + 10], dtype=np.int64)
    (window,) = iter_windows(times, "1d", origin=0)
    assert (window.index, window.start) == (1, 86400)


def test_windows_edge_cases() -> None:
    assert list(iter_windows(np.array([], dtype=np.int64), 10)) == []
    with pytest.raises(ValueError, match="positive"):
        list(iter_windows(np.array([1], dtype=np.int64), 0))
