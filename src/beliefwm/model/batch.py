"""Windows of posts, collated for one pass through the world model.

A batch holds several windows at once. Posts point at their author's slot, and
author slots point at their window's slot; the slots of one window are
contiguous and windows come in order, so each window's authors are one slice of
the author rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class WindowBatch:
    """Posts of several windows.

    Attributes:
        embeddings: ``(P, input_dim)`` post sentence embeddings.
        post_user: ``(P,)`` author slot of each post, in ``[0, U)``.
        user_window: ``(U,)`` window slot of each author, non-decreasing from 0
            to ``num_windows - 1`` with every window present.
        num_windows: Number of windows.
        user_stance: ``(U,)`` each author's mean stance score in the window
            (NaN without a scored post), or ``None`` when no scores are attached.
    """

    embeddings: Tensor
    post_user: Tensor
    user_window: Tensor
    num_windows: int
    user_stance: Tensor | None = None

    def __post_init__(self) -> None:
        """Check that the slots are consistent.

        Raises:
            ValueError: If the posts and slots do not line up.
        """
        if self.embeddings.shape[0] != self.post_user.shape[0]:
            raise ValueError("every post needs an author slot")
        counts = torch.bincount(self.user_window, minlength=self.num_windows)
        if counts.numel() != self.num_windows or bool((counts == 0).any()):
            raise ValueError(f"every one of the {self.num_windows} windows needs an author")
        if bool((self.user_window[1:] < self.user_window[:-1]).any()):
            raise ValueError("authors must be grouped by window, in window order")

    @property
    def num_users(self) -> int:
        """Number of author slots."""
        return int(self.user_window.shape[0])

    def segments(self) -> list[tuple[int, int]]:
        """``(start, end)`` of each window's author rows."""
        counts = torch.bincount(self.user_window, minlength=self.num_windows)
        ends = torch.cumsum(counts, dim=0).tolist()
        return [(end - int(count), end) for end, count in zip(ends, counts.tolist(), strict=True)]

    def to(self, device: torch.device | str) -> WindowBatch:
        """The same batch on ``device``."""
        return WindowBatch(
            self.embeddings.to(device),
            self.post_user.to(device),
            self.user_window.to(device),
            self.num_windows,
            None if self.user_stance is None else self.user_stance.to(device),
        )


@dataclass(frozen=True, slots=True)
class VolumeBatch:
    """How many people each pair's windows had, for the mass head.

    Attributes:
        log_users: ``(B,)`` source windows' log active users.
        change: ``(B,)`` observed change of log active users from source to
            target (computed in double precision before the cast).
        phase: ``(B, 4)`` target windows' calendar phase.
        action: ``(B, A)`` the news acting on each source's first push, or ``None``.
        source_phase: ``(B, 4)`` source windows' calendar phase, or ``None``.
    """

    log_users: Tensor
    change: Tensor
    phase: Tensor
    action: Tensor | None = None
    source_phase: Tensor | None = None


@dataclass(frozen=True, slots=True)
class TransitionBatch:
    """Pairs of windows: target window ``i`` comes ``stride`` windows after source ``i``.

    Attributes:
        source: The windows the crowds start from.
        target: The windows the pushed crowds are compared with.
        stride: Windows between a source and its target; the crowd is pushed
            this many times before the comparison.
        volume: Active users of the pairs, for a model with a mass head.
    """

    source: WindowBatch
    target: WindowBatch
    stride: int = 1
    volume: VolumeBatch | None = None

    def __post_init__(self) -> None:
        """Check that sources and targets pair up.

        Raises:
            ValueError: If the counts differ or the stride is not positive.
        """
        if self.source.num_windows != self.target.num_windows:
            raise ValueError("every source window needs one target window")
        if self.stride < 1:
            raise ValueError(f"stride must be positive, got {self.stride}")
