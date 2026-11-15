"""Context and target halves of each user's endorsements, for training the belief map."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

# Every user's items are reshuffled once per this many batches.
RESHUFFLE_EVERY: Final = 25


class EndorsementSampler:
    """Draws, for a batch of users, two disjoint samples of the items each endorsed.

    A user's items are shuffled; the first half is the pool of the context and
    the second half the pool of the target, so no item is on both sides. Each
    side is drawn from its pool with replacement.
    """

    def __init__(
        self,
        event_user: NDArray[np.int64],
        event_item: NDArray[np.int64],
        *,
        num_users: int,
        min_items: int = 6,
        seed: int = 0,
        event_time: NDArray[np.int64] | NDArray[np.float64] | None = None,
    ) -> None:
        """Index the events by user.

        Args:
            event_user: User of every endorsement.
            event_item: Item of every endorsement.
            num_users: Number of users.
            min_items: Users with fewer endorsements are never drawn.
            seed: Seed of the shuffles and draws.
            event_time: When given, a user's items are not shuffled but kept in
                this order: the context pool is the earlier half of a user's
                endorsements and the target pool the later half.

        Raises:
            ValueError: If no user has ``min_items`` endorsements, or ``min_items < 2``.
        """
        if min_items < 2:
            raise ValueError("a user needs two items to have a context and a target")
        self._ordered = event_time is not None
        if event_time is None:
            order = np.argsort(event_user, kind="stable")
        else:
            order = np.lexsort((event_time, event_user))
        self._user = event_user[order]
        self._items = event_item[order]
        self._start = np.searchsorted(self._user, np.arange(num_users + 1))
        self._count = np.diff(self._start)
        self.users: NDArray[np.int64] = np.flatnonzero(self._count >= min_items)
        if self.users.size == 0:
            raise ValueError(f"no user has {min_items} endorsements")
        self._rng = np.random.default_rng(seed)
        self._shuffled = self._items
        self._calls = 0

    def sample(
        self, batch_users: int, set_size: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Item ids of the context and of the target, ``(B, set_size)`` each."""
        if not self._ordered and self._calls % RESHUFFLE_EVERY == 0:
            keys = self._rng.random((self._items.shape[0],))
            self._shuffled = self._items[np.lexsort((keys, self._user))]
        self._calls += 1
        size = min(batch_users, self.users.size)
        users = self._rng.choice(self.users, size, replace=False)
        count = self._count[users][:, None]
        half = count // 2
        low = (self._rng.random((size, set_size)) * half).astype(np.int64)
        high = half + (self._rng.random((size, set_size)) * (count - half)).astype(np.int64)
        start = self._start[users][:, None]
        return self._shuffled[start + low], self._shuffled[start + high]
