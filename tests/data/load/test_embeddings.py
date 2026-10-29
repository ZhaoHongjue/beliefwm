"""Tests for :mod:`beliefwm.data.load.embeddings`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from beliefwm.data.load.embeddings import EmbeddingStore


def _store(directory: Path, times: list[int], *, rows: int | None = None) -> Path:
    directory.mkdir(parents=True)
    count = len(times) if rows is None else rows
    np.save(directory / "embeddings.npy", np.arange(count * 2, dtype=np.float16).reshape(count, 2))
    np.save(directory / "time.npy", np.array(times, dtype=np.int64))
    np.save(directory / "userid_codes.npy", np.array([0, 1, 0][: len(times)], dtype=np.int64))
    np.save(directory / "userid_vocab.npy", np.array(["alice", "bob"]))
    manifest = {
        "model_name": "m",
        "dimension": 2,
        "dtype": "float16",
        "count": count,
        "num_users": 2,
        "source": "posts.jsonl",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def test_load_and_read(tmp_path: Path) -> None:
    store = EmbeddingStore.load(_store(tmp_path / "s", [0, 10, 100]))
    assert store.count == 3
    assert store.manifest.model_name == "m"
    assert store.userids(np.array([0, 1, 2], dtype=np.int64)) == ["alice", "bob", "alice"]
    windows = store.windows(50)
    assert [w.rows.tolist() for w in windows] == [[0, 1], [2]]
    assert store.rows(windows[1].rows).tolist() == [[4.0, 5.0]]


def test_load_rejects_misaligned_arrays(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="differ in length"):
        EmbeddingStore.load(_store(tmp_path / "s", [0, 10, 100], rows=2))


def test_load_rejects_bad_manifest(tmp_path: Path) -> None:
    directory = _store(tmp_path / "s", [0])
    (directory / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        EmbeddingStore.load(directory)
