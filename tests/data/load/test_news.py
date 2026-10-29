"""Tests for :mod:`beliefwm.data.load.news`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from beliefwm.data.load.news import NewsChunk, NewsReaction, read_news_chunks, read_reactions


def test_read_chunks_round_trip(tmp_path: Path) -> None:
    chunk = NewsChunk(time="2022-06-01T00:00:00+00:00", userid="bbc", text="t", url="u", chunk=2)
    path = tmp_path / "news.jsonl"
    path.write_text(json.dumps(chunk.to_dict()) + "\n", encoding="utf-8")
    assert list(read_news_chunks(path)) == [chunk]


def test_read_chunks_rejects_incomplete_rows(tmp_path: Path) -> None:
    path = tmp_path / "news.jsonl"
    path.write_text('{"time": "t", "userid": "bbc", "text": "x", "url": "u"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="malformed news chunk"):
        list(read_news_chunks(path))


def test_read_reactions_with_unrated_rows(tmp_path: Path) -> None:
    path = tmp_path / "reactions.jsonl"
    rows = [
        NewsReaction(url="a", time="2022-06-01T00:00:00+00:00", direction=-0.5, attention=3.0),
        {"url": "b", "time": "2022-06-02T00:00:00+00:00", "direction": None, "attention": "x"},
    ]
    lines = [json.dumps(row.to_dict() if isinstance(row, NewsReaction) else row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    first, second = read_reactions(path)
    assert first.rated
    assert (first.direction, first.attention) == (-0.5, 3.0)
    assert not second.rated
    assert math.isnan(second.direction)


def test_read_reactions_requires_url_and_time(tmp_path: Path) -> None:
    path = tmp_path / "reactions.jsonl"
    path.write_text('{"url": "a", "direction": 0, "attention": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="without url/time"):
        read_reactions(path)
