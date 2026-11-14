from __future__ import annotations

import numpy as np
import torch

from beliefwm.v6.data import Corpus
from beliefwm.v6.evaluate import (
    eta_squared,
    forecast,
    forecast_days,
    kl_rows,
    mutual_information,
    news_composition,
    news_tilt,
    read,
    ridge_r2,
    user_table,
)
from beliefwm.v6.fit import FitConfig, fit, run_inputs
from beliefwm.v6.model import V6Config


def _settings(**changes: object) -> FitConfig:
    base: dict[str, object] = {
        "steps": 60,
        "batch_users": 16,
        "set_size": 4,
        "min_items": 4,
        "runs": 2,
        "run_length": 6,
        "burn_in": 2,
        "min_users": 2,
        "horizons": 2,
        "log_every": 1000,
    }
    return FitConfig(**(base | changes))  # type: ignore[arg-type]


def test_run_inputs_number_slots_and_windows(corpus: Corpus) -> None:
    items, slot, slot_window = run_inputs(corpus, np.array([0, 5]), 3)
    assert items.shape == slot.shape
    assert int(slot.max()) + 1 == slot_window.shape[0]
    assert set(slot_window.tolist()) <= set(range(6))
    first = int(corpus.window_slots[3]) - int(corpus.window_slots[0])
    assert torch.all(slot_window[:first] < 3)
    assert torch.all(slot_window[first:] >= 3)


def test_fit_separates_the_camps(corpus: Corpus) -> None:
    config = V6Config(input_dim=8, belief_dim=4, prototypes=2)
    model = fit(corpus, 16, config, _settings())
    reading = read(model, corpus)
    assert reading.composition.shape == (corpus.num_windows, 2)
    assert np.allclose(reading.composition.sum(1), 1.0, atol=1e-5)
    # the two camps of users land on different prototypes
    camp = corpus.slot_user % 2
    hard = reading.slot_assignment.argmax(1).numpy()
    agreement = (hard == camp).mean()
    assert max(agreement, 1 - agreement) > 0.95
    # and the readings that go with it
    _, features, stance = user_table(corpus, reading.slot_assignment.double().numpy(), (0, 24))
    assert ridge_r2(features, stance) > 0.9
    users = corpus.window_users()
    ahead = forecast(model, reading.composition, users, 2)
    assert ahead.shape == (corpus.num_windows - 1, 2)
    days = forecast_days(model, reading.composition, users, 2, np.full(4, 0.25))
    assert days.shape == (5, 2)
    assert np.allclose(days.sum(1), 1.0, atol=1e-5)


def test_fit_without_the_person_loss_or_with_the_encoder_in_the_dynamics(corpus: Corpus) -> None:
    config = V6Config(input_dim=8, belief_dim=4, prototypes=2)
    for changes in ({"person_weight": 0.0}, {"encoder_dynamics": True}, {"dynamics_weight": 0.0}):
        model = fit(corpus, 16, config, _settings(steps=5, **changes))
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


def test_scores() -> None:
    labels = np.array([0, 0, 1, 1])
    assert mutual_information(labels, labels) == 1.0
    assert abs(mutual_information(labels, np.array([0, 1, 0, 1]))) < 1e-9
    assert eta_squared(labels, np.array([1.0, 1.0, 3.0, 3.0])) == 1.0
    assert eta_squared(np.array([0, 1, 0, 1]), np.array([1.0, 1.0, 3.0, 3.0])) == 0.0
    shares = np.array([[0.5, 0.5], [0.9, 0.1]])
    assert np.allclose(kl_rows(shares, shares), 0.0)
    assert kl_rows(shares, shares[::-1])[0] > 0
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, 3))
    assert ridge_r2(features, features @ np.array([1.0, -2.0, 0.5])) > 0.99


def test_news_tilt_recovers_a_planted_gain(corpus: Corpus) -> None:
    rng = np.random.default_rng(0)
    forecast_clr = rng.normal(size=(40, 3))
    news = rng.normal(size=(40, 3))
    observed = forecast_clr + 0.3 * news
    tilted, gain = news_tilt(forecast_clr, observed, news, np.arange(20), np.ones(40))
    assert abs(gain - 0.3) < 1e-9
    assert np.allclose(tilted, observed)


def test_news_composition_reads_news_with_the_tweets_encoder(corpus: Corpus) -> None:
    model = fit(corpus, 16, V6Config(input_dim=8, belief_dim=4, prototypes=2), _settings(steps=5))
    articles = torch.randn(6, 8)
    day = np.array([0, 0, 1, 3, 3, 9])
    shares = news_composition(model, corpus, articles, day, np.ones(6), 4)
    assert shares.shape == (4, 2)
    assert np.allclose(shares.sum(1), 0.0, atol=1e-9)  # centred log-ratios
    assert np.isfinite(shares).all()
