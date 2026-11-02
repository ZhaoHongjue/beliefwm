"""Tests for :mod:`beliefwm.population.load`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from beliefwm.data.catalog import DatasetSpec, get_dataset, utc_date
from beliefwm.population.load import load_post_stances, load_series

DAY = 86400
START = int(utc_date("2022-06-01").timestamp())


def _write_dataset(root: Path, spec: DatasetSpec, times: np.ndarray, gold: list[int]) -> None:
    count = times.size
    store = spec.embeddings_dir(root)
    store.mkdir(parents=True)
    np.save(store / "embeddings.npy", np.zeros((count, 2), dtype=np.float16))
    np.save(store / "time.npy", times)
    np.save(store / "userid_codes.npy", np.arange(count, dtype=np.int64) % 40)
    np.save(store / "userid_vocab.npy", np.array([f"u{k}" for k in range(40)]))
    manifest = {"model_name": "m", "dimension": 2, "count": count, "num_users": 40, "source": "p"}
    (store / "manifest.json").write_text(json.dumps(manifest))
    rng = np.random.default_rng(0)
    for model in ("a", "b"):
        merged = spec.scores_dir(root) / model / "merged"
        merged.mkdir(parents=True)
        np.save(merged / "score.npy", rng.uniform(-1, 1, count).astype(np.float32))
        np.save(merged / "rating.npy", np.zeros(count, dtype=np.float32))
        np.save(merged / "confidence.npy", np.ones(count, dtype=np.float32))
        np.save(merged / "distribution.npy", np.zeros((count, 5), dtype=np.float16))
    if gold:
        spec.gold_path(root).parent.mkdir(parents=True)
        rows = [{"row": k, "text": "t", "rating": rating} for k, rating in enumerate(gold)]
        spec.gold_path(root).write_text("\n".join(json.dumps(row) for row in rows))


@pytest.fixture
def spec() -> DatasetSpec:
    return get_dataset("ukpolitics")


def test_series_from_stores(tmp_path: Path, spec: DatasetSpec) -> None:
    times = START + np.repeat(np.arange(4) * DAY, 80)
    _write_dataset(tmp_path, spec, times, gold=[])
    series = load_series(spec, "1d", root=tmp_path)
    assert series.length == 4
    assert series.users.tolist() == [40] * 4
    assert series.counts.sum(axis=0).tolist() == pytest.approx([160 / 3] * 3, abs=8)  # thirds


def test_gold_sets_the_split(tmp_path: Path, spec: DatasetSpec) -> None:
    times = START + np.repeat(np.arange(4) * DAY, 80)
    _write_dataset(tmp_path, spec, times, gold=[1, 1, 3, 5])
    series = load_series(spec, "1d", root=tmp_path)
    shares = series.counts.sum(axis=0) / series.counts.sum()
    assert shares[0] == pytest.approx(0.5, abs=0.06)


def test_since_drops_early_posts(tmp_path: Path, spec: DatasetSpec) -> None:
    early = np.full(40, START - 400 * DAY)
    times = np.concatenate([early, START + np.repeat(np.arange(3) * DAY, 80)])
    _write_dataset(tmp_path, spec, times, gold=[])
    series = load_series(spec, "1d", root=tmp_path, since=utc_date("2022-06-01"))
    assert series.starts.tolist() == [START, START + DAY, START + 2 * DAY]


def test_post_stances_align_with_the_store(tmp_path: Path, spec: DatasetSpec) -> None:
    early = np.full(40, START - 400 * DAY)
    times = np.concatenate([early, START + np.repeat(np.arange(3) * DAY, 80)])
    _write_dataset(tmp_path, spec, times, gold=[])
    stances = load_post_stances(spec, root=tmp_path, since=utc_date("2022-06-01"))
    assert stances.shape == (280,)
    assert np.isnan(stances[:40]).all()
    assert np.isfinite(stances[40:]).all()
    assert stances[40:].min() >= -1.0 and stances[40:].max() <= 1.0
