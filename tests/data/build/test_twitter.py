"""Tests for :mod:`beliefwm.data.build.twitter`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.cleaning import RawPost
from beliefwm.data.build.twitter import iter_tweets, read_tweet


def test_reads_api_v2_tweet() -> None:
    record = {"author_id": "42", "created_at": "2022-03-01T12:00:00.000Z", "text": "hi"}
    assert read_tweet(record) == RawPost(
        moment=datetime(2022, 3, 1, 12, tzinfo=UTC), userid="42", text="hi"
    )


def test_integer_author_and_missing_text() -> None:
    post = read_tweet({"author_id": 42, "created_at": "2022-03-01T12:00:00+00:00"})
    assert post is not None
    assert (post.userid, post.text) == ("42", "")


@pytest.mark.parametrize(
    "record",
    [
        {"created_at": "2022-03-01T12:00:00Z", "text": "x"},
        {"author_id": True, "created_at": "2022-03-01T12:00:00Z"},
        {"author_id": "1", "created_at": "yesterday"},
        {"author_id": "1", "created_at": 1653368371},
    ],
)
def test_tweets_without_author_or_time_are_dropped(record: dict[str, object]) -> None:
    assert read_tweet(record) is None


def test_iter_tweets(tmp_path: Path) -> None:
    path = tmp_path / "tweets.jsonl"
    rows = [
        {"author_id": str(i), "created_at": "2022-03-01T12:00:00Z", "text": "t"} for i in (1, 2)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [post.userid for post in iter_tweets([path])] == ["1", "2"]


def test_iter_tweets_keeps_one_language(tmp_path: Path) -> None:
    path = tmp_path / "tweets.jsonl"
    records = [
        {"author_id": "1", "created_at": "2023-10-07T00:00:00.000Z", "text": "a", "lang": "en"},
        {"author_id": "2", "created_at": "2023-10-07T00:00:00.000Z", "text": "b", "lang": "fr"},
        {"author_id": "3", "created_at": "2023-10-07T00:00:00.000Z", "text": "c"},
    ]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    assert [post.userid for post in iter_tweets([path], language="en")] == ["1"]
    assert len(list(iter_tweets([path]))) == 3
