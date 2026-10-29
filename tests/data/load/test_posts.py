"""Tests for :mod:`beliefwm.data.load.posts`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.load.posts import Post, parse_time, read_posts, to_epoch


@pytest.mark.parametrize(
    "text",
    [
        "2022-06-01T12:00:00+00:00",
        "2022-06-01T12:00:00Z",
        "2022-06-01T12:00:00",
        "2022-06-01T14:00:00+02:00",
    ],
)
def test_parse_time_returns_utc(text: str) -> None:
    assert parse_time(text) == datetime(2022, 6, 1, 12, tzinfo=UTC)


def test_to_epoch_drops_fractions() -> None:
    assert to_epoch("1970-01-01T00:00:01.9+00:00") == 1


def test_read_posts(tmp_path: Path) -> None:
    path = tmp_path / "posts.jsonl"
    post = Post(time="2022-06-01T12:00:00+00:00", userid="u", text="hi")
    path.write_text(json.dumps(post.to_dict()) + "\n", encoding="utf-8")
    assert list(read_posts(path)) == [post]


def test_read_posts_rejects_incomplete_rows(tmp_path: Path) -> None:
    path = tmp_path / "posts.jsonl"
    path.write_text('{"time": "t", "userid": 5, "text": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="without string"):
        list(read_posts(path))
