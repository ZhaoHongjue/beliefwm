"""Tests for :mod:`beliefwm.labeling.score_dataset` with a fake scorer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from beliefwm.data.load.scores import ScoreStore
from beliefwm.labeling.prompts import DEFAULT_PROMPT, VARIANTS, PromptConfig
from beliefwm.labeling.rating import TopicScore
from beliefwm.labeling.score_dataset import (
    ScoreSummary,
    ShardProgress,
    count_posts,
    iter_text_chunks,
    merge_shards,
    score_shard,
    shard_bounds,
)
from beliefwm.labeling.topics import Topic, get_topic


@dataclass
class FakeScorer:
    """Scores post ``"p<i>"`` as ``i / 100``; fails after ``fail_after`` posts if set."""

    prompt: PromptConfig = DEFAULT_PROMPT
    fail_after: int | None = None
    seen: list[str] = field(default_factory=list)

    @property
    def topic(self) -> Topic:
        return get_topic("gun_control")

    @property
    def model_name(self) -> str:
        return "fake/model"

    def score(self, texts: Sequence[str]) -> list[TopicScore]:
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise RuntimeError("interrupted")
        self.seen.extend(texts)
        return [TopicScore(int(t[1:]) / 100, 3.0, 1.0, (0.0, 0.0, 1.0, 0.0, 0.0)) for t in texts]


def _posts(tmp_path: Path, count: int) -> Path:
    path = tmp_path / "posts.jsonl"
    rows = [
        {"time": "2022-06-01T00:00:00+00:00", "userid": "u", "text": f"p{i}"} for i in range(count)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("total", "shards", "expected"),
    [(10, 3, [(0, 4), (4, 7), (7, 10)]), (2, 3, [(0, 1), (1, 2), (2, 2)]), (5, 1, [(0, 5)])],
)
def test_shard_bounds(total: int, shards: int, expected: list[tuple[int, int]]) -> None:
    assert [shard_bounds(total, i, shards) for i in range(shards)] == expected


def test_shard_bounds_rejects_bad_index() -> None:
    with pytest.raises(ValueError, match="outside"):
        shard_bounds(10, 2, 2)


def test_text_chunks(tmp_path: Path) -> None:
    path = _posts(tmp_path, 7)
    assert count_posts(path) == 7
    assert list(iter_text_chunks(path, 2, 7, 2)) == [["p2", "p3"], ["p4", "p5"], ["p6"]]


def test_single_shard_writes_merged_store(tmp_path: Path) -> None:
    posts = _posts(tmp_path, 5)
    directory = score_shard(
        posts,
        tmp_path / "m",
        FakeScorer(),
        topic_key="gun_control",
        model_slug="fake",
        chunk_size=2,
    )
    assert directory == tmp_path / "m" / "merged"
    store = ScoreStore.load(directory)
    np.testing.assert_allclose(store.score, [0.0, 0.01, 0.02, 0.03, 0.04], atol=1e-7)
    assert store.distribution.shape == (5, 5)
    summary = ScoreSummary.read(directory)
    assert (summary.topic, summary.prompt_variant, summary.rows) == (
        "gun_control",
        "rubric+rules",
        (0, 5),
    )
    assert store.model == "fake/model"


def test_interrupted_shard_resumes_where_it_stopped(tmp_path: Path) -> None:
    posts, model_dir = _posts(tmp_path, 6), tmp_path / "m"
    with pytest.raises(RuntimeError, match="interrupted"):
        score_shard(
            posts, model_dir, FakeScorer(fail_after=2), topic_key="t", model_slug="f", chunk_size=2
        )
    assert ShardProgress.read(model_dir / "merged") == ShardProgress(0, 6, 2)
    resumed = FakeScorer()
    score_shard(posts, model_dir, resumed, topic_key="t", model_slug="f", chunk_size=2)
    assert resumed.seen == ["p2", "p3", "p4", "p5"]
    np.testing.assert_allclose(
        ScoreStore.load(model_dir / "merged").score, np.arange(6) / 100, atol=1e-7
    )


def test_resume_refuses_other_rows(tmp_path: Path) -> None:
    posts, model_dir = _posts(tmp_path, 6), tmp_path / "m"
    score_shard(posts, model_dir, FakeScorer(), topic_key="t", model_slug="f", total=4)
    with pytest.raises(ValueError, match="holds rows"):
        score_shard(posts, model_dir, FakeScorer(), topic_key="t", model_slug="f")


def test_shards_merge_into_the_same_store(tmp_path: Path) -> None:
    posts, model_dir = _posts(tmp_path, 7), tmp_path / "m"
    for shard in range(3):
        score_shard(
            posts,
            model_dir,
            FakeScorer(prompt=VARIANTS["simple-1-5"].prompt),
            topic_key="t",
            model_slug="f",
            shard=shard,
            num_shards=3,
        )
    store = merge_shards(model_dir, 3)
    np.testing.assert_allclose(store.score, np.arange(7) / 100, atol=1e-7)
    summary = ScoreSummary.read(model_dir / "merged")
    assert (summary.shards, summary.rows, summary.prompt_variant) == (3, (0, 7), "simple-1-5")


def test_merge_needs_every_shard_finished(tmp_path: Path) -> None:
    posts, model_dir = _posts(tmp_path, 4), tmp_path / "m"
    score_shard(posts, model_dir, FakeScorer(), topic_key="t", model_slug="f", num_shards=2)
    with pytest.raises(ValueError, match="missing or unfinished"):
        merge_shards(model_dir, 2)


def test_empty_file_and_custom_prompt(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no posts"):
        score_shard(
            _posts(tmp_path, 0), tmp_path / "m", FakeScorer(), topic_key="t", model_slug="f"
        )
    custom = FakeScorer(prompt=PromptConfig(max_chars=10))
    directory = score_shard(
        _posts(tmp_path, 1), tmp_path / "c", custom, topic_key="t", model_slug="f"
    )
    assert ScoreSummary.read(directory).prompt_variant == "custom"
