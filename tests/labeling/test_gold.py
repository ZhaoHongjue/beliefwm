"""Tests for :mod:`beliefwm.labeling.gold`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from beliefwm.labeling.gold import (
    GoldItem,
    bootstrap_ci,
    confusion,
    disagreement,
    draw_candidates,
    evaluate,
    gold_scores,
    hard_rows,
    paired_bootstrap,
    rating_histogram,
    read_gold,
    uniform_rows,
    worst_errors,
    write_gold,
)

RATINGS = [1, 2, 3, 4, 5, 3, 1, 5]
PERFECT = gold_scores(RATINGS)


def test_round_trip_and_labelled_filter(tmp_path: Path) -> None:
    items = [GoldItem(3, "a", 4, "hard", "n"), GoldItem(1, "b", 0)]
    path = tmp_path / "gold.jsonl"
    assert write_gold(path, items) == 2
    assert read_gold(path) == items[:1]
    assert read_gold(path, labelled_only=False) == items


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (
            ['{"row": 1, "text": "a", "rating": 2}', '{"row": 1, "text": "b", "rating": 3}'],
            "repeats",
        ),
        (['{"row": 1, "rating": 2}'], "not a gold item"),
        (['{"row": 1, "text": "a", "rating": 2, "stratum": "odd"}'], "unknown stratum"),
    ],
)
def test_read_rejects_bad_files(tmp_path: Path, lines: list[str], message: str) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_gold(path)


def test_uniform_rows_are_reproducible() -> None:
    assert uniform_rows(100, 5, 7) == uniform_rows(100, 5, 7)
    assert len(set(uniform_rows(100, 5, 7))) == 5
    with pytest.raises(ValueError, match="cannot draw"):
        uniform_rows(3, 4, 0)


def test_hard_rows_come_from_the_top_tail() -> None:
    spread = np.arange(100, dtype=np.float64)
    rows = hard_rows(spread, 5, 0, exclude=[99])
    assert all(90 <= row < 99 for row in rows)
    with pytest.raises(ValueError, match="only"):
        hard_rows(spread, 20, 0)
    with pytest.raises(ValueError, match="two models"):
        disagreement([spread])
    assert disagreement([np.zeros(2), np.array([2.0, 0.0])]).tolist() == [1.0, 0.0]


def test_draw_candidates(tmp_path: Path) -> None:
    path = tmp_path / "posts.jsonl"
    texts = [f"post {i}" if i != 3 else " " for i in range(50)]
    path.write_text(
        "".join(json.dumps({"time": "t", "userid": "u", "text": t}) + "\n" for t in texts),
        encoding="utf-8",
    )
    spread = np.r_[np.zeros(30), np.ones(20)]
    items = draw_candidates(path, 50, random=5, seed=1, spread=spread, hard=2)
    assert [item.row for item in items] == sorted(item.row for item in items)
    assert sum(item.stratum == "hard" for item in items) == 2
    assert all(item.text == f"post {item.row}" and item.rating == 0 for item in items)
    with pytest.raises(ValueError, match="disagreement"):
        draw_candidates(path, 50, random=1, seed=1, hard=1)


def test_perfect_predictions() -> None:
    result = evaluate(RATINGS, PERFECT)
    assert result.spearman == pytest.approx(1.0)
    assert (result.sign_accuracy, result.flip_rate, result.mae) == (1.0, 0.0, 0.0)
    assert result.gold_neutral_rate == pytest.approx(2 / 8)
    assert confusion(RATINGS, PERFECT).tolist() == [[3, 0, 0], [0, 2, 0], [0, 0, 3]]


def test_inverted_predictions_flip_every_side() -> None:
    result = evaluate(RATINGS, -PERFECT)
    assert result.flip_rate == 1.0
    assert result.polar_accuracy == 0.0
    with pytest.raises(ValueError, match="gold ratings against"):
        evaluate(RATINGS, PERFECT[:3])


def test_bootstrap() -> None:
    noisy = PERFECT + np.random.default_rng(0).normal(scale=0.3, size=len(RATINGS))
    low, high = bootstrap_ci(RATINGS, noisy, resamples=200)
    assert low <= evaluate(RATINGS, noisy).spearman <= high
    difference, low, high = paired_bootstrap(RATINGS, noisy, noisy, resamples=50)
    assert (difference, low, high) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="differ in length"):
        paired_bootstrap(RATINGS, noisy, noisy[:2])


def test_worst_errors_and_histogram() -> None:
    items = [GoldItem(i, "t", r) for i, r in enumerate(RATINGS)]
    predicted = PERFECT.copy()
    predicted[2] = 1.0
    (worst, score, error), *_ = worst_errors(items, predicted, limit=1)
    assert (worst.row, score, error) == (2, 1.0, 1.0)
    assert rating_histogram(items[:2]) == {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
