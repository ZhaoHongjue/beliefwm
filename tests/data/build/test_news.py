"""Tests for :mod:`beliefwm.data.build.news`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.news import gdelt_daily_reactions, read_coling_chunk, select_coling_news
from beliefwm.data.load.news import NewsChunk

SINCE = datetime(2022, 6, 1, tzinfo=UTC)
UNTIL = datetime(2022, 7, 1, tzinfo=UTC)


def _chunk(url: str, published: str, belong: object = "liz", seq: int = 0) -> dict[str, object]:
    return {
        "site": "bbc",
        "url": url,
        "title": "Title",
        "content": "Body  text\nhere",
        "published": published,
        "belong": belong,
        "chunk_seq": seq,
    }


def test_chunk_puts_title_first_and_collapses_space() -> None:
    assert read_coling_chunk(_chunk("u", "2022-06-02T09:00:00")) == NewsChunk(
        time="2022-06-02T09:00:00+00:00",
        userid="bbc",
        text="Title. Body text here",
        url="u",
        chunk=0,
    )


@pytest.mark.parametrize("missing", ["site", "url", "content", "published"])
def test_chunk_without_required_field_is_dropped(missing: str) -> None:
    record = _chunk("u", "2022-06-02T09:00:00")
    del record[missing]
    assert read_coling_chunk(record) is None


def test_select_by_tag_period_dedupe_and_time() -> None:
    records = [
        _chunk("b", "2022-06-03T00:00:00Z"),
        _chunk("a", "2022-06-02T00:00:00Z", belong=["other", "liz"]),
        _chunk("a", "2022-06-02T00:00:00Z", belong="liz"),  # repeated for another corpus
        _chunk("c", "2022-06-02T00:00:00Z", belong="other"),
        _chunk("d", "2022-07-01T00:00:00Z"),  # outside the period
    ]
    chunks = select_coling_news(records, ["liz"], SINCE, UNTIL)
    assert [chunk.url for chunk in chunks] == ["a", "b"]


def _timeline(path: Path, rows: list[tuple[str, int, int]]) -> Path:
    data = [{"date": f"{day}T000000Z", "value": value, "norm": norm} for day, value, norm in rows]
    path.write_text(json.dumps({"timeline": [{"series": "Article Count", "data": data}]}))
    return path


def test_gdelt_count_and_share(tmp_path: Path) -> None:
    files = [
        _timeline(tmp_path / "1.json", [("20220602", 5, 1000), ("20220601", 3, 2000)]),
        _timeline(tmp_path / "2.json", [("20220602", 7, 1000)]),  # later download wins
    ]
    count = gdelt_daily_reactions(files, "count")
    assert [(row.url, row.time, row.attention) for row in count] == [
        ("gdelt:20220601", "2022-06-01T12:00:00+00:00", 4.0),
        ("gdelt:20220602", "2022-06-02T12:00:00+00:00", 8.0),
    ]
    assert all(row.direction == 0.0 for row in count)
    share = gdelt_daily_reactions(files, "share")
    assert [row.attention for row in share] == [1.0 + 1e4 * 3 / 2000, 1.0 + 1e4 * 7 / 1000]


def test_gdelt_rejects_malformed_response(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"timeline": []}))
    with pytest.raises(ValueError, match="no timeline"):
        gdelt_daily_reactions([path], "count")
