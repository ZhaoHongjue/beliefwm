"""Tests for :mod:`beliefwm.data.build.reddit`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.reddit import build_reddit_posts, in_sample, read_comment

SINCE = datetime(2022, 6, 1, tzinfo=UTC)
UNTIL = datetime(2022, 6, 2, tzinfo=UTC)
NOON = int(datetime(2022, 6, 1, 12, tzinfo=UTC).timestamp())


def _comment(comment_id: str, created: int, author: str = "a", body: str = "a comment") -> str:
    record = {"id": comment_id, "created_utc": created, "author": author, "body": body}
    return json.dumps(record) + "\n"


def test_read_comment() -> None:
    read = read_comment({"id": "x", "created_utc": str(NOON), "author": "a", "body": "b"})
    assert read is not None
    comment_id, post = read
    assert (comment_id, post.userid, post.text) == ("x", "a", "b")
    assert post.moment == datetime(2022, 6, 1, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    "record",
    [{"created_utc": NOON}, {"id": "x"}, {"id": "x", "created_utc": True}],
)
def test_comment_without_id_or_time_is_dropped(record: dict[str, object]) -> None:
    assert read_comment(record) is None


def test_sample_is_deterministic_and_roughly_uniform() -> None:
    ids = [f"id{i}" for i in range(3000)]
    kept = [comment_id for comment_id in ids if in_sample(comment_id, 3)]
    assert kept == [comment_id for comment_id in ids if in_sample(comment_id, 3)]
    assert 900 < len(kept) < 1100
    assert all(in_sample(comment_id, 1) for comment_id in ids)


def test_build_dedupes_filters_and_sorts(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text(
        _comment("late", NOON + 60, "z")
        + _comment("early", NOON, "y")
        + _comment("deleted", NOON, "[deleted]")
        + _comment("outside", int(UNTIL.timestamp())),
        encoding="utf-8",
    )
    # A second, overlapping download repeats "late"; its first copy is the one kept.
    second.write_text(_comment("late", NOON + 60, "changed"), encoding="utf-8")
    posts = build_reddit_posts([first, second], since=SINCE, until=UNTIL, sample_every=1)
    assert [post.userid for post in posts] == ["y", "z"]
