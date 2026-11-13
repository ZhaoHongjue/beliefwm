"""Cutting a dataset into time windows and pairing them into training transitions.

Posts are binned into fixed-width windows counted from the earliest post kept
(an optional ``since`` drops older posts first). Windows with too few distinct
authors are dropped: their crowd is too thin to say anything about the
population. A *step* is a retained window whose successor is the very next
window in time; a transition across a gap left by a dropped window is not one
step, so it is never trained on.

Within a window, posts are ordered by author code and then by row, and authors
get slots in code order -- the order the original implementation used, so the
same seed sees the same batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.data.load.windows import parse_duration
from beliefwm.model.batch import TransitionBatch, WindowBatch

DEFAULT_MIN_USERS: Final = 30


@dataclass(frozen=True, slots=True)
class WindowPosts:
    """The posts of one window.

    Attributes:
        rows: Embedding-store rows of the posts, grouped by author.
        post_user: Author slot of each post, in ``[0, num_users)``.
        num_users: Authors in the window.
    """

    rows: NDArray[np.int64]
    post_user: NDArray[np.int64]
    num_users: int


def _user_means(
    values: NDArray[np.float64], post_user: NDArray[np.int64], num_users: int
) -> NDArray[np.float32]:
    """``(U,)`` each author's mean of the non-NaN post values; NaN if there is none."""
    scored = ~np.isnan(values)
    counts = np.bincount(post_user[scored], minlength=num_users)
    sums = np.bincount(post_user[scored], weights=values[scored], minlength=num_users)
    means = np.full(num_users, np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means.astype(np.float32)


class WindowIndex:
    """The retained windows of a dataset and access to their posts.

    Args:
        embeddings: ``(N, D)`` post embeddings (may be memory-mapped).
        times: ``(N,)`` post times, epoch seconds.
        users: ``(N,)`` author codes.
        width: Window width in seconds.
        min_users: Drop windows with fewer distinct authors.
        since: Drop posts before this moment; the first window starts at the
            earliest post kept, as in :func:`beliefwm.population.load.load_series`.
        post_stances: ``(N,)`` every post's stance score (NaN: not scored). With
            it, batches carry each author's mean stance, for a model whose loss
            reads it.

    Raises:
        ValueError: If the arrays differ in length or no post is kept.
    """

    def __init__(
        self,
        embeddings: NDArray[Any],
        times: NDArray[np.int64],
        users: NDArray[np.int64],
        width: int,
        *,
        min_users: int = DEFAULT_MIN_USERS,
        since: datetime | None = None,
        post_stances: NDArray[np.float64] | None = None,
    ) -> None:
        if not embeddings.shape[0] == times.size == users.size:
            raise ValueError("embeddings, times and users must cover the same posts")
        if post_stances is not None and post_stances.size != times.size:
            raise ValueError("post_stances must cover the same posts")
        self.post_stances = post_stances
        kept = np.arange(times.size, dtype=np.int64)
        if since is not None:
            kept = np.flatnonzero(times >= int(since.timestamp())).astype(np.int64)
        if kept.size == 0:
            raise ValueError("no posts to cut into windows")
        self.embeddings = embeddings
        self.width = width
        origin = int(times[kept].min())
        ordinals = (times[kept] - origin) // width
        order = np.lexsort((users[kept], ordinals))
        sorted_ordinals, self._users = ordinals[order], users[kept][order]
        self._rows = kept[order]
        windows, first = np.unique(sorted_ordinals, return_index=True)
        last = np.append(first[1:], order.size)
        authors = np.array(
            [np.unique(self._users[lo:hi]).size for lo, hi in zip(first, last, strict=True)]
        )
        keep = authors >= min_users
        self.starts = (origin + windows[keep] * width).astype(np.int64)
        self.users_per_window = authors[keep].astype(np.int64)
        self._bounds = np.stack([first[keep], last[keep]], axis=1).astype(np.int64)

    @classmethod
    def from_store(
        cls,
        store: EmbeddingStore,
        width: str | int,
        *,
        min_users: int = DEFAULT_MIN_USERS,
        since: datetime | None = None,
        post_stances: NDArray[np.float64] | None = None,
    ) -> WindowIndex:
        """The windows of a dataset's embedding store (e.g. width ``"3h"``)."""
        seconds = parse_duration(width) if isinstance(width, str) else width
        return cls(
            store.embeddings,
            store.times,
            store.userid_codes,
            seconds,
            min_users=min_users,
            since=since,
            post_stances=post_stances,
        )

    @property
    def num_windows(self) -> int:
        """Retained windows."""
        return int(self.starts.size)

    def steps(self) -> NDArray[np.int64]:
        """Windows whose successor is the very next window in time."""
        return np.flatnonzero(np.diff(self.starts) == self.width).astype(np.int64)

    def chain_starts(self, steps: NDArray[np.int64], depth: int) -> NDArray[np.int64]:
        """The ``steps`` from which ``depth`` consecutive steps all lie in ``steps``.

        These are the sources from which a transition ``depth`` windows ahead can
        be trained without crossing a gap or leaving the allowed steps.
        """
        allowed = {int(step) for step in steps}
        return np.array(
            [t for t in steps if all(int(t) + h in allowed for h in range(depth))], dtype=np.int64
        )

    def window(self, index: int) -> WindowPosts:
        """The posts of retained window ``index``."""
        lo, hi = (int(value) for value in self._bounds[index])
        _, post_user = np.unique(self._users[lo:hi], return_inverse=True)
        return WindowPosts(
            rows=self._rows[lo:hi],
            post_user=post_user.astype(np.int64),
            num_users=int(self.users_per_window[index]),
        )

    def batch(self, indices: NDArray[np.int64], device: torch.device | str) -> WindowBatch:
        """Several windows collated for one pass, in the order given."""
        windows = [self.window(int(index)) for index in indices]
        offsets = np.cumsum([0] + [w.num_users for w in windows[:-1]])
        rows = np.concatenate([w.rows for w in windows])
        post_user = np.concatenate([w.post_user + o for w, o in zip(windows, offsets, strict=True)])
        user_window = np.repeat(np.arange(len(windows)), [w.num_users for w in windows])
        stance = None
        if self.post_stances is not None:
            stance = torch.from_numpy(
                _user_means(self.post_stances[rows], post_user, user_window.size)
            ).to(device)
        return WindowBatch(
            torch.from_numpy(np.asarray(self.embeddings[rows], dtype=np.float32)).to(device),
            torch.from_numpy(post_user).to(device),
            torch.from_numpy(user_window).to(device),
            len(windows),
            stance,
        )

    def transitions(
        self, sources: NDArray[np.int64], stride: int, device: torch.device | str
    ) -> TransitionBatch:
        """Each source window paired with the window ``stride`` steps later."""
        return TransitionBatch(
            self.batch(sources, device), self.batch(sources + stride, device), stride
        )
