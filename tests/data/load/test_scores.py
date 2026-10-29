"""Tests for :mod:`beliefwm.data.load.scores`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from beliefwm.data.load.scores import ScoreStore, find_score_stores, load_scores


def _merged(topic_dir: Path, model: str, scores: list[float], *, summary: bool = True) -> Path:
    directory = topic_dir / model / "merged"
    directory.mkdir(parents=True)
    count = len(scores)
    np.save(directory / "score.npy", np.array(scores, dtype=np.float32))
    np.save(directory / "rating.npy", np.zeros(count, dtype=np.float32))
    np.save(directory / "confidence.npy", np.ones(count, dtype=np.float32))
    np.save(directory / "distribution.npy", np.zeros((count, 5), dtype=np.float16))
    if summary:
        (directory / "summary.json").write_text(json.dumps({"model": "Q/q", "topic": "t"}))
    return directory


def test_store_load(tmp_path: Path) -> None:
    store = ScoreStore.load(_merged(tmp_path, "q", [0.5, -0.5]))
    assert (store.count, store.model, store.topic) == (2, "Q/q", "t")
    bare = ScoreStore.load(_merged(tmp_path, "r", [0.0], summary=False))
    assert bare.model == "unknown"


def test_store_rejects_misaligned_arrays(tmp_path: Path) -> None:
    directory = _merged(tmp_path, "q", [0.5, -0.5])
    np.save(directory / "rating.npy", np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="differ in length"):
        ScoreStore.load(directory)


def test_find_skips_unfinished_and_shards(tmp_path: Path) -> None:
    _merged(tmp_path, "b", [0.1])
    _merged(tmp_path, "a", [0.2])
    (tmp_path / "c" / "merged").mkdir(parents=True)  # unfinished: no score.npy
    (tmp_path / "a" / "shard_0").mkdir()
    assert list(find_score_stores(tmp_path)) == ["a", "b"]
    assert find_score_stores(tmp_path / "missing") == {}


def test_load_scores(tmp_path: Path) -> None:
    _merged(tmp_path, "a", [0.25, -1.0])
    _merged(tmp_path, "b", [0.5, 0.0])
    scores = load_scores(tmp_path, expected_rows=2)
    assert {model: values.tolist() for model, values in scores.items()} == {
        "a": [0.25, -1.0],
        "b": [0.5, 0.0],
    }
    assert list(load_scores(tmp_path, models=["b"])) == ["b"]


@pytest.mark.parametrize(
    ("models", "expected_rows", "error"),
    [
        (["z"], None, FileNotFoundError),
        (None, 3, ValueError),
    ],
)
def test_load_scores_errors(
    tmp_path: Path, models: list[str] | None, expected_rows: int | None, error: type[Exception]
) -> None:
    _merged(tmp_path, "a", [0.25, -1.0])
    with pytest.raises(error):
        load_scores(tmp_path, models=models, expected_rows=expected_rows)


def test_load_scores_rejects_different_lengths(tmp_path: Path) -> None:
    _merged(tmp_path, "a", [0.25, -1.0])
    _merged(tmp_path, "b", [0.5])
    with pytest.raises(ValueError, match="different row counts"):
        load_scores(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_scores(tmp_path / "empty")
