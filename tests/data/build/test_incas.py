"""Tests for :mod:`beliefwm.data.build.incas`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.cleaning import RawPost
from beliefwm.data.build.incas import epoch_to_datetime, iter_incas_posts, read_incas_post

MOMENT = datetime(2022, 5, 24, 4, 59, 31, tzinfo=UTC)


def _record(**fields: object) -> dict[str, object]:
    return {"contentText": "text", "timePublished": 1653368371, **fields}


@pytest.mark.parametrize(
    ("twitter", "author", "expected"),
    [
        ({"twitterUserId": "123", "twitterAuthorScreenname": "abc"}, None, "123"),
        ({"twitterUserId": None, "twitterAuthorScreenname": " abc "}, None, "abc"),
        ({}, "Boston.com", "Boston.com"),
    ],
)
def test_author_prefers_twitter_id(
    twitter: dict[str, object], author: str | None, expected: str
) -> None:
    record = _record(mediaTypeAttributes={"twitterData": twitter}, author=author)
    post = read_incas_post(record)
    assert post is not None
    assert post.userid == expected


@pytest.mark.parametrize(
    "record",
    [
        {"contentText": "x", "timePublished": 1653368371},  # no author
        {"author": "a", "contentText": "x"},  # no time
        {"author": "a", "timePublished": True},
        {"author": "a", "timePublished": "not a number"},
        {"author": "a", "timePublished": -5},
    ],
)
def test_unattributable_or_undated_records_are_dropped(record: dict[str, object]) -> None:
    assert read_incas_post(record) is None


def test_text_falls_back_to_title() -> None:
    post = read_incas_post({"author": "a", "title": "headline", "timePublished": 1653368371})
    assert post == RawPost(moment=MOMENT, userid="a", text="headline")


@pytest.mark.parametrize("scale", [1, 1e3, 1e6, 1e9])
def test_epoch_unit_is_detected(scale: float) -> None:
    assert epoch_to_datetime(1653368371 * scale) == MOMENT


def test_numeric_string_time_is_accepted() -> None:
    post = read_incas_post(_record(author="a", timePublished="1653368371000"))
    assert post is not None
    assert post.moment == MOMENT


def test_iter_reads_files_in_order_and_skips_bad_lines(tmp_path: Path) -> None:
    first, second = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    first.write_text(json.dumps(_record(author="a")) + "\n{broken\n", encoding="utf-8")
    second.write_text(json.dumps(_record(author="b")) + "\n", encoding="utf-8")
    assert [post.userid for post in iter_incas_posts([first, second])] == ["a", "b"]
