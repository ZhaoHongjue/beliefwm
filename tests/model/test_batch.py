"""Tests for :mod:`beliefwm.model.batch`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.model.batch import TransitionBatch, WindowBatch


def _batch(user_window: list[int], num_windows: int, posts: int = 4) -> WindowBatch:
    users = len(user_window)
    return WindowBatch(
        torch.zeros(posts, 2),
        torch.arange(posts) % users,
        torch.tensor(user_window),
        num_windows,
    )


def test_segments_slice_each_windows_users() -> None:
    batch = _batch([0, 0, 1, 2, 2], 3, posts=6)
    assert batch.num_users == 5
    assert batch.segments() == [(0, 2), (2, 3), (3, 5)]


@pytest.mark.parametrize(
    ("user_window", "num_windows", "posts", "message"),
    [
        ([0, 1], 2, 3, None),
        ([0, 2], 3, 2, "needs an author"),
        ([1, 0], 2, 2, "grouped by window"),
    ],
)
def test_slots_are_validated(
    user_window: list[int], num_windows: int, posts: int, message: str | None
) -> None:
    if message is None:
        _batch(user_window, num_windows, posts)
        return
    with pytest.raises(ValueError, match=message):
        _batch(user_window, num_windows, posts)


def test_posts_need_authors() -> None:
    with pytest.raises(ValueError, match="author slot"):
        WindowBatch(torch.zeros(3, 2), torch.zeros(2, dtype=torch.long), torch.tensor([0]), 1)


def test_transition_batch_pairs_windows() -> None:
    one, two = _batch([0], 1), _batch([0, 1], 2)
    assert TransitionBatch(one, one, stride=3).stride == 3
    with pytest.raises(ValueError, match="one target"):
        TransitionBatch(one, two)
    with pytest.raises(ValueError, match="positive"):
        TransitionBatch(one, one, stride=0)
