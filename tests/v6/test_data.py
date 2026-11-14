from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from beliefwm.v6.data import Corpus, load_corpus
from tests.v6.conftest import START, write_corpus


def test_windows_and_slots_are_contiguous(corpus: Corpus) -> None:
    assert corpus.hours == 6
    assert corpus.per_day == 4
    assert corpus.num_windows == 24
    assert np.all(np.diff(corpus.slot_window) >= 0)
    for window in range(corpus.num_windows):
        low, high = corpus.window_events[window], corpus.window_events[window + 1]
        first, last = corpus.window_slots[window], corpus.window_slots[window + 1]
        assert np.all(corpus.slot_window[first:last] == window)
        if high > low:
            assert corpus.event_slot[low:high].min() == first
            assert corpus.event_slot[low:high].max() == last - 1
            assert np.all(corpus.event_time[low:high] // (6 * 3600) == window)
    # a slot is one user in one window
    pairs = set(zip(corpus.slot_user.tolist(), corpus.slot_window.tolist(), strict=True))
    assert len(pairs) == corpus.slot_user.shape[0]
    assert corpus.window_users().sum() == corpus.slot_user.shape[0]


def test_other_languages_are_dropped(corpus: Corpus) -> None:
    assert 59 not in corpus.event_item  # the one French item


def test_embeddings_are_centred_and_unit(corpus: Corpus) -> None:
    norms = corpus.embeddings.float().norm(dim=1)
    assert np.allclose(norms.numpy(), 1.0, atol=2e-3)
    # the two camps point apart once the common direction is taken off
    cosine = corpus.embeddings[0].float() @ corpus.embeddings[1].float()
    assert float(cosine) < 0.0


def test_slot_stance_is_the_mean_of_scored_items(corpus: Corpus) -> None:
    stance = corpus.slot_stance()
    assert stance.shape == corpus.slot_user.shape
    known = stance[~np.isnan(stance)]
    assert set(np.round(known, 6)) == {-0.5, 0.5}


def test_retweets_carry_their_window(corpus: Corpus) -> None:
    assert corpus.retweet_user.shape == corpus.retweet_item.shape == corpus.retweet_window.shape
    assert 0 < corpus.retweet_user.shape[0] < corpus.event_item.shape[0]


def test_window_must_divide_a_day(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    with pytest.raises(ValueError, match="does not divide"):
        load_corpus(tmp_path, start=START, center_before_day=4, hours=5)
