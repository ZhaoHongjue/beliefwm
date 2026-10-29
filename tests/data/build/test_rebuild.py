"""Tests for :mod:`beliefwm.data.build.rebuild` against a miniature datasets root."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from beliefwm.data.build.rebuild import (
    rebuild_gdelt_feed,
    rebuild_news_chunks,
    rebuild_posts,
    recipe_inputs,
)
from beliefwm.data.catalog import (
    ColingNewsRecipe,
    DatasetSpec,
    GdeltRecipe,
    NewsFeed,
    PostsRecipe,
)
from beliefwm.data.load.news import read_news_chunks, read_reactions
from beliefwm.data.load.posts import read_posts

SINCE = datetime(2022, 6, 1, tzinfo=UTC)
UNTIL = datetime(2022, 7, 1, tzinfo=UTC)


def _spec(posts: PostsRecipe, news_chunks: ColingNewsRecipe | None = None) -> DatasetSpec:
    return DatasetSpec(
        name="demo",
        description="test",
        platform="twitter",
        topic="t",
        role="development",
        stem="demo_posts",
        posts=posts,
        news_chunks=news_chunks,
    )


def _write(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_incas_recipe_cleans_and_keeps_active_authors(tmp_path: Path) -> None:
    rows = [
        {
            "author": author,
            "contentText": f"post {i} is long enough",
            "timePublished": 1654041600 + i,
        }
        for i, author in enumerate(["a", "a", "b"])
    ]
    _write(tmp_path / "demo" / "raw" / "1.jsonl", rows)
    spec = _spec(PostsRecipe("incas", ("raw/*.jsonl",), min_user_posts=2))
    destination = tmp_path / "out.jsonl"
    assert rebuild_posts(spec, destination, tmp_path) == 2
    assert {post.userid for post in read_posts(destination)} == {"a"}


def test_twitter_recipe_applies_period(tmp_path: Path) -> None:
    rows = [
        {
            "author_id": "1",
            "created_at": "2022-06-05T00:00:00Z",
            "text": "a tweet inside the period",
        },
        {
            "author_id": "2",
            "created_at": "2022-07-05T00:00:00Z",
            "text": "a tweet after the period",
        },
    ]
    _write(tmp_path / "demo" / "raw" / "tweets.jsonl", rows)
    spec = _spec(PostsRecipe("coling_twitter", ("raw/tweets.jsonl",), since=SINCE, until=UNTIL))
    destination = tmp_path / "out.jsonl"
    assert rebuild_posts(spec, destination, tmp_path) == 1


def test_reddit_recipe_requires_its_settings(tmp_path: Path) -> None:
    _write(tmp_path / "demo" / "raw" / "c.jsonl", [])
    spec = _spec(PostsRecipe("arctic_shift_reddit", ("raw/c.jsonl",)))
    with pytest.raises(ValueError, match="sample_every"):
        rebuild_posts(spec, tmp_path / "out.jsonl", tmp_path)


def test_reddit_recipe(tmp_path: Path) -> None:
    rows = [{"id": "x", "created_utc": 1654041600, "author": "a", "body": "hello there"}]
    _write(tmp_path / "demo" / "raw" / "c.jsonl", rows)
    recipe = PostsRecipe(
        "arctic_shift_reddit", ("raw/c.jsonl",), since=SINCE, until=UNTIL, sample_every=1
    )
    destination = tmp_path / "out.jsonl"
    assert rebuild_posts(_spec(recipe), destination, tmp_path) == 1


def test_missing_raw_input_is_an_error(tmp_path: Path) -> None:
    spec = _spec(PostsRecipe("incas", ("raw/*.jsonl",)))
    with pytest.raises(FileNotFoundError, match="no raw file"):
        recipe_inputs(spec, tmp_path)


def test_news_chunks(tmp_path: Path) -> None:
    chunk = {
        "site": "bbc",
        "url": "u",
        "content": "body",
        "published": "2022-06-02T00:00:00Z",
        "belong": "demo",
    }
    _write(tmp_path / "news.jsonl", [chunk])
    recipe = ColingNewsRecipe(("demo",), SINCE, UNTIL, input="news.jsonl")
    spec = _spec(PostsRecipe("incas", ()), news_chunks=recipe)
    destination = tmp_path / "chunks.jsonl"
    assert rebuild_news_chunks(spec, destination, tmp_path) == 1
    assert [c.url for c in read_news_chunks(destination)] == ["u"]
    with pytest.raises(ValueError, match="no COLING"):
        rebuild_news_chunks(_spec(PostsRecipe("incas", ())), destination, tmp_path)


def test_gdelt_feed(tmp_path: Path) -> None:
    timeline = {"timeline": [{"data": [{"date": "20220601T000000Z", "value": 2, "norm": 10}]}]}
    (tmp_path / "gdelt").mkdir()
    (tmp_path / "gdelt" / "1.json").write_text(json.dumps(timeline))
    feed = NewsFeed("gdelt_count", "x.jsonl", GdeltRecipe("gdelt", "count"))
    destination = tmp_path / "feed.jsonl"
    assert rebuild_gdelt_feed(feed, destination, tmp_path) == 1
    assert read_reactions(destination)[0].attention == 3.0
    with pytest.raises(ValueError, match="not built from GDELT"):
        rebuild_gdelt_feed(NewsFeed("coling", "x.jsonl"), destination, tmp_path)
