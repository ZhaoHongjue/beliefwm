"""Tests for :mod:`beliefwm.train.windows`."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from beliefwm.train.windows import WindowIndex

# Posts at hours 0,1 (window 0), 3,4 (window 1), 9 (window 3); width 3h.
TIMES = np.array([0, 3600, 3 * 3600, 4 * 3600, 9 * 3600, 9 * 3600 + 5], dtype=np.int64)
USERS = np.array([7, 2, 5, 5, 1, 4], dtype=np.int64)
EMBEDDINGS = np.arange(6 * 2, dtype=np.float16).reshape(6, 2)


def _index(min_users: int = 1) -> WindowIndex:
    return WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, min_users=min_users)


def test_windows_and_steps_skip_gaps() -> None:
    index = _index()
    assert index.starts.tolist() == [0, 3 * 3600, 9 * 3600]
    assert index.users_per_window.tolist() == [2, 1, 2]
    assert index.steps().tolist() == [0]  # window 1 -> 3 crosses the empty window 2


def test_thin_windows_are_dropped() -> None:
    index = _index(min_users=2)
    assert index.starts.tolist() == [0, 9 * 3600]
    assert index.steps().tolist() == []


def test_posts_are_grouped_by_author_code() -> None:
    window = _index().window(0)
    assert window.rows.tolist() == [1, 0]  # author 2 before author 7
    assert window.post_user.tolist() == [0, 1]
    assert window.num_users == 2


def test_chain_starts_need_every_intermediate_step() -> None:
    index = _index()
    steps = np.array([0, 1, 2, 4, 5], dtype=np.int64)
    assert index.chain_starts(steps, 2).tolist() == [0, 1, 4]
    assert index.chain_starts(steps, 3).tolist() == [0]


def test_batch_and_transitions() -> None:
    index = _index()
    batch = index.batch(np.array([2, 0]), "cpu")
    assert batch.num_windows == 2
    assert batch.user_window.tolist() == [0, 0, 1, 1]
    assert batch.post_user.tolist() == [0, 1, 2, 3]
    assert torch.equal(batch.embeddings[0], torch.tensor([8.0, 9.0]))  # row 4, author 1
    pair = index.transitions(np.array([0]), 1, "cpu")
    assert (pair.source.num_users, pair.target.num_users, pair.stride) == (2, 1, 1)


def test_since_drops_early_posts_and_keeps_store_rows() -> None:
    since = datetime.fromtimestamp(3 * 3600, tz=UTC)
    index = WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, min_users=1, since=since)
    assert index.starts.tolist() == [3 * 3600, 9 * 3600]  # counted from hour 3
    assert index.window(0).rows.tolist() == [2, 3]
    assert index.window(1).rows.tolist() == [4, 5]


def test_since_moves_the_window_origin() -> None:
    since = datetime.fromtimestamp(3600, tz=UTC)
    index = WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, min_users=1, since=since)
    assert index.starts.tolist() == [3600, 4 * 3600, 7 * 3600]  # posts at 1,3 | 4 | 9 h
    assert index.steps().tolist() == [0, 1]


def test_no_since_keeps_every_post() -> None:
    since = datetime.fromtimestamp(0, tz=UTC)
    index = WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, min_users=1, since=since)
    assert index.starts.tolist() == _index().starts.tolist()
    assert index.window(2).rows.tolist() == _index().window(2).rows.tolist()


def test_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match="same posts"):
        WindowIndex(EMBEDDINGS, TIMES[:3], USERS, 10)
    with pytest.raises(ValueError, match="no posts"):
        WindowIndex(EMBEDDINGS[:0], TIMES[:0], USERS[:0], 10)
    with pytest.raises(ValueError, match="no posts"):
        WindowIndex(EMBEDDINGS, TIMES, USERS, 10, since=datetime.fromtimestamp(10**6, tz=UTC))


def test_batches_carry_each_authors_mean_stance() -> None:
    # Window 1 holds two posts of author 5; window 0 authors 2 (row 1) and 7 (row 0).
    stances = np.array([1.0, np.nan, 0.5, -1.5, 2.0, np.nan])
    index = WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, min_users=1, post_stances=stances)
    batch = index.batch(np.array([1, 0]), "cpu")
    assert batch.user_stance is not None
    assert batch.user_stance[0].item() == pytest.approx(-0.5)
    assert torch.isnan(batch.user_stance[1]) and batch.user_stance[2].item() == pytest.approx(1.0)
    assert _index().batch(np.array([0]), "cpu").user_stance is None
    with pytest.raises(ValueError, match="post_stances"):
        WindowIndex(EMBEDDINGS, TIMES, USERS, 3 * 3600, post_stances=stances[:3])
