"""Tests for :mod:`beliefwm.data.build.cleaning`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.cleaning import (
    RawPost,
    RedditCleaning,
    StandardCleaning,
    TextNormalizer,
    clean_posts,
    in_period,
    write_posts,
)
from beliefwm.data.load.posts import Post

MOMENT = datetime(2022, 6, 1, 12, 0, tzinfo=UTC)


def _raw(text: str, userid: str = "u1", moment: datetime = MOMENT) -> RawPost:
    return RawPost(moment=moment, userid=userid, text=text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("RT @someone: Hello world", "Hello world"),
        ("see https://t.co/abc and www.x.com now", "see and now"),
        ("pic.twitter.com/xyz cool pic here", "cool pic here"),
        ("Tom &amp; Jerry", "Tom & Jerry"),
        ("\uff46\uff55\uff4c\uff4c width", "full width"),  # fullwidth letters
        ("  lots\n\tof   space ", "lots of space"),
        ("@user #tag kept", "@user #tag kept"),
        ("", ""),
    ],
)
def test_normalizer_defaults(text: str, expected: str) -> None:
    assert TextNormalizer().normalize(text) == expected


def test_normalizer_removes_mentions_and_hashtags_when_asked() -> None:
    normalizer = TextNormalizer(remove_mentions=True, remove_hashtags=True)
    assert normalizer.normalize("@user hi #tag there") == "hi there"


def test_standard_cleaning_keeps_long_posts_with_iso_time() -> None:
    post = StandardCleaning().clean(_raw("This one is fine indeed https://t.co/x"))
    assert post == Post(
        time="2022-06-01T12:00:00+00:00", userid="u1", text="This one is fine indeed"
    )


@pytest.mark.parametrize("text", ["four words only here", "https://t.co/x one two three four", ""])
def test_standard_cleaning_drops_short_posts(text: str) -> None:
    assert StandardCleaning().clean(_raw(text)) is None


@pytest.mark.parametrize(
    ("userid", "text"),
    [
        ("[deleted]", "a real comment"),
        ("AutoModerator", "a real comment"),
        ("", "a comment"),
        ("u1", "[deleted]"),
        ("u1", "[removed]"),
        ("u1", "  ab  "),
    ],
)
def test_reddit_cleaning_drops_placeholders_and_tiny_bodies(userid: str, text: str) -> None:
    assert RedditCleaning().clean(_raw(text, userid)) is None


def test_reddit_cleaning_keeps_text_as_written_but_stripped_and_capped() -> None:
    post = RedditCleaning(max_chars=12).clean(_raw("  Tom &amp; Jerry\n https://x.co  "))
    assert post is not None
    assert post.text == "Tom &amp; Je"


@pytest.mark.parametrize(
    ("since", "until", "expected"),
    [
        (None, None, True),
        (MOMENT, None, True),
        (None, MOMENT, False),
        (datetime(2022, 6, 2, tzinfo=UTC), None, False),
    ],
)
def test_in_period_is_half_open(
    since: datetime | None, until: datetime | None, expected: bool
) -> None:
    assert in_period(MOMENT, since, until) is expected


def test_clean_posts_filters_period_and_rule_in_order() -> None:
    early = datetime(2022, 5, 1, tzinfo=UTC)
    raws = [
        _raw("a first post that is long", "a"),
        _raw("too early but long enough", "b", early),
        _raw("no", "c"),
    ]
    posts = list(clean_posts(raws, StandardCleaning(), since=datetime(2022, 6, 1, tzinfo=UTC)))
    assert [post.userid for post in posts] == ["a"]


def _rows(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_write_posts_keeps_everyone_by_default(tmp_path: Path) -> None:
    posts = [Post("t1", "a", "x"), Post("t2", "b", "y")]
    destination = tmp_path / "out" / "posts.jsonl"
    assert write_posts(destination, posts) == 2
    assert _rows(destination) == [post.to_dict() for post in posts]


def test_write_posts_keeps_active_authors_in_order(tmp_path: Path) -> None:
    posts = [Post("t1", "a", "x"), Post("t2", "b", "y"), Post("t3", "a", "z")]
    destination = tmp_path / "posts.jsonl"
    assert write_posts(destination, posts, min_user_posts=2) == 2
    assert [row["time"] for row in _rows(destination)] == ["t1", "t3"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["posts.jsonl"]
