"""Tests for :mod:`beliefwm.data.catalog`."""

from __future__ import annotations

from pathlib import Path

import pytest

from beliefwm.data.catalog import DATASETS, get_dataset


def test_names_are_unique() -> None:
    names = [spec.name for spec in DATASETS]
    assert len(names) == len(set(names)) == 7


def test_paths_follow_the_layout() -> None:
    spec = get_dataset("ukpolitics")
    root = Path("/root")
    assert spec.posts_path(root) == root / "ukpolitics/processed/ukpolitics_sample33.jsonl"
    assert spec.embeddings_dir(root) == root / "ukpolitics/embeddings/ukpolitics_sample33"
    assert spec.scores_dir(root) == root / "ukpolitics/scores/ukpolitics_sample33/liz_truss"
    assert spec.news_chunks_path(root) == root / "ukpolitics/news/ukpolitics_news.jsonl"


def test_reddit_recipes_have_period_and_sample() -> None:
    for spec in DATASETS:
        if spec.posts.source == "arctic_shift_reddit":
            assert spec.posts.since is not None
            assert spec.posts.until is not None
            assert spec.posts.sample_every is not None


def test_news_feed_lookup() -> None:
    spec = get_dataset("uk_liz_truss")
    assert spec.news_feed("coling").path == "uk_liz_truss/news/uk_liz_truss_reactions.jsonl"
    with pytest.raises(KeyError, match="no news feed"):
        get_dataset("texasgun").news_feed("coling")


def test_unknown_dataset() -> None:
    with pytest.raises(KeyError, match="unknown dataset"):
        get_dataset("us_elec2020")
