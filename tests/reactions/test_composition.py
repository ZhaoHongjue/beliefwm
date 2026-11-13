from __future__ import annotations

import numpy as np
import pytest

from beliefwm.reactions.composition import (
    cells_forecast,
    count_equation,
    reversion_forecast,
    score_forecast,
    user_days,
)


def _events(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """300 users with a fixed score each; a weekly rhythm decides who speaks."""
    rng = np.random.default_rng(seed)
    score = np.repeat([-1.0, 0.0, 1.0], 100)
    user, day = [], []
    for t in range(70):
        chance = np.where(score > 0, 0.3 + 0.4 * (t % 7 == 0), 0.5)
        speaks = np.flatnonzero(rng.random(300) < chance)
        user.append(speaks)
        day.append(np.full(speaks.size, t))
    users = np.concatenate(user)
    return users, np.concatenate(day), score[users]


def test_user_days_class_by_tercile_and_count() -> None:
    user, day, score = _events()
    rows = user_days(user, day, score, cut_day=40)
    assert rows.counts.sum() == rows.user.size
    assert set(rows.label.tolist()) == {0, 1, 2}
    assert (rows.label[rows.user >= 200] == 2).all()


def test_user_days_mark_unscored_days() -> None:
    rows = user_days(
        np.array([0, 1, 2, 3]), np.array([0, 0, 0, 1]), np.array([0.0, 1.0, 2.0, np.nan]), cut_day=1
    )
    assert rows.label.tolist() == [0, 1, 2, -1]
    assert rows.counts.sum() == 3


def test_score_forecast_is_zero_for_the_truth() -> None:
    counts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    truth = np.roll(counts, -1, axis=0)
    assert score_forecast(truth, counts, np.array([0, 1])) == {
        "total": 0.0,
        "volume": 0.0,
        "share": 0.0,
    }


def test_count_equation_learns_the_weekly_rhythm() -> None:
    series = (100.0 + 80.0 * (np.arange(84) % 7 == 0))[:, None]
    forecast = count_equation(series, first_test=42)
    days = np.arange(42, 83)
    assert forecast[days, 0] == pytest.approx(series[days + 1, 0], rel=0.05)
    assert (forecast[:42] == 0).all()


def test_forecasts_beat_persistence_on_a_rhythm() -> None:
    user, day, score = _events()
    rows = user_days(user, day, score, cut_day=40)
    test = np.arange(40, 69)
    persistence = score_forecast(rows.counts, rows.counts, test)
    reversion = score_forecast(reversion_forecast(rows.counts, first_test=40), rows.counts, test)
    cells = score_forecast(
        cells_forecast(rows, np.clip(rows.label, 0, None), first_test=40), rows.counts, test
    )
    assert reversion["volume"] < persistence["volume"]
    assert cells["share"] < persistence["share"]
