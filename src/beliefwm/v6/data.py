"""A corpus as windows of user-windows, for BeliefWMv6.

Time is cut into windows of a fixed length (a number of hours dividing 24). A
*slot* is one user in one window: everything they posted or retweeted in it
(timed endorsements of items in the corpus language). A window's crowd is its
slots. The person loss reads a second view of the same tables: every user's
retweets, whose windows say which of them a training period may use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional

from beliefwm.reactions.tables import POST, RETWEET, RETWEET_UNTIMED, ReactionTables

HOUR = 3600.0
# Per corpus: epoch seconds of day 0 (a UTC midnight) and the number of days read.
PERIODS: dict[str, tuple[float, int]] = {
    "uk_liz_truss": (1654041600.0, 166),  # from 2022-06-01
    "russophobia": (1651190400.0, 240),  # from 2022-04-29, when the daily volume becomes steady
    "ruwar": (1645488000.0, 160),  # from 2022-02-22, when the daily volume becomes steady
}


@dataclass(frozen=True, slots=True)
class Corpus:
    """Everything BeliefWMv6 reads of one corpus.

    Events are the timed endorsements, sorted by window and then by user, so a
    window's events and slots are contiguous.

    Attributes:
        embeddings: ``(I, E)`` item embeddings, centred on the training items
            and normalised; half precision, on the training device.
        center: ``(E,)`` the centre taken off the raw embeddings; other texts
            (news) must be prepared with the same one.
        stance: ``(I,)`` LLM stance of every item, NaN where unscored.
        item_window: ``(I,)`` window an item was posted in (may be negative).
        event_item: ``(V,)`` item of every event.
        event_time: ``(V,)`` seconds of every event since ``start``.
        event_slot: ``(V,)`` slot of every event.
        slot_user: ``(S,)`` user of every slot.
        slot_window: ``(S,)`` window of every slot, non-decreasing.
        window_slots: ``(T + 1,)`` first slot of every window; window ``t`` owns
            ``[window_slots[t], window_slots[t + 1])``.
        window_events: ``(T + 1,)`` first event of every window.
        num_users: Users of the tables.
        start: Epoch seconds of window 0.
        hours: Length of a window.
        texts: Text of every item.
        retweet_user: ``(R,)`` user of every timed retweet (any day).
        retweet_item: ``(R,)`` its item.
        retweet_window: ``(R,)`` its window.
    """

    embeddings: Tensor
    center: Tensor
    stance: NDArray[np.float64]
    item_window: NDArray[np.int64]
    event_item: NDArray[np.int64]
    event_time: NDArray[np.float64]
    event_slot: NDArray[np.int64]
    slot_user: NDArray[np.int64]
    slot_window: NDArray[np.int64]
    window_slots: NDArray[np.int64]
    window_events: NDArray[np.int64]
    num_users: int
    start: float
    hours: int
    texts: tuple[str, ...]
    retweet_user: NDArray[np.int64]
    retweet_item: NDArray[np.int64]
    retweet_window: NDArray[np.int64]

    @property
    def num_windows(self) -> int:
        """Windows of the corpus."""
        return int(self.window_slots.shape[0]) - 1

    @property
    def per_day(self) -> int:
        """Windows in a day."""
        return 24 // self.hours

    def window_users(self) -> NDArray[np.int64]:
        """``(T,)`` slots (active users) of every window."""
        return np.diff(self.window_slots)

    def slot_stance(self) -> NDArray[np.float64]:
        """``(S,)`` mean LLM stance of each slot's scored items, NaN without any."""
        scores = self.stance[self.event_item]
        scored = ~np.isnan(scores)
        size = self.slot_user.shape[0]
        total = np.bincount(self.event_slot[scored], weights=scores[scored], minlength=size)
        count = np.bincount(self.event_slot[scored], minlength=size)
        with np.errstate(invalid="ignore"):
            mean: NDArray[np.float64] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        return mean


def load_corpus(
    directory: Path,
    *,
    start: float,
    center_before_day: int,
    hours: int = 24,
    language: str = "en",
    untimed: bool = False,
    device: str = "cpu",
) -> Corpus:
    """Read a corpus' reaction tables, embeddings and stance scores.

    Args:
        directory: ``outputs/reactions/<dataset>``: ``tables/``, the Qwen3
            embeddings and ``llm_stance.npy``.
        start: Epoch seconds of window 0 (a UTC midnight).
        center_before_day: Items posted before this day give the embedding
            centre (the first training block: no later item leaks into it).
        hours: Length of a window; must divide 24.
        language: Items of other languages are dropped; '' keeps all.
        untimed: Whether the person loss also reads the retweets that have no
            time. Such a retweet is dated by the window its item was posted in:
            a training period then reads only items it has seen, though a few
            of those retweets were made after it.
        device: Where the embeddings go.
    """
    tables = ReactionTables.load(directory / "tables")
    raw = np.load(directory / "emb_Qwen3-Embedding-0.6B.npy", mmap_mode="r")
    stance = np.load(directory / "llm_stance.npy")
    in_language = np.ones(tables.num_items, dtype=np.bool_)
    if language and (tables.item_language != "").any():  # ruwar's tables carry no language
        in_language = tables.item_language == language
    if 24 % hours:
        raise ValueError(f"a window of {hours} hours does not divide a day")
    span = hours * HOUR
    item_window = np.floor((tables.item_time - start) / span).astype(np.int64)

    embeddings = torch.from_numpy(np.asarray(raw)).to(device)
    early = torch.from_numpy(in_language & (item_window < center_before_day * (24 // hours))).to(
        device
    )
    center = embeddings[early].float().mean(dim=0)
    prepared = torch.empty_like(embeddings)
    for low in range(0, embeddings.shape[0], 65536):
        block = embeddings[low : low + 65536].float() - center
        prepared[low : low + 65536] = functional.normalize(block, dim=1).half()

    event_window = np.floor((tables.event_time - start) / span).astype(np.int64)
    keep = (
        np.isin(tables.event_kind, (POST, RETWEET))
        & in_language[tables.event_item]
        & (event_window >= 0)
    )
    user, item, day = tables.event_user[keep], tables.event_item[keep], event_window[keep]
    kind, moment = tables.event_kind[keep], tables.event_time[keep] - start
    order = np.lexsort((user, day))
    user, item, day, kind, moment = user[order], item[order], day[order], kind[order], moment[order]
    num_windows = (int(day.max()) // (24 // hours) + 1) * (24 // hours)
    first = np.ones(user.shape[0], dtype=np.bool_)
    first[1:] = (user[1:] != user[:-1]) | (day[1:] != day[:-1])
    event_slot = np.cumsum(first) - 1
    slot_user, slot_window = user[first], day[first]
    retweet = kind == RETWEET
    retweet_user, retweet_item, retweet_window = user[retweet], item[retweet], day[retweet]
    if untimed:
        loose = (tables.event_kind == RETWEET_UNTIMED) & in_language[tables.event_item]
        loose_item = tables.event_item[loose]
        retweet_user = np.concatenate([retweet_user, tables.event_user[loose]])
        retweet_item = np.concatenate([retweet_item, loose_item])
        retweet_window = np.concatenate([retweet_window, item_window[loose_item]])
    return Corpus(
        embeddings=prepared,
        center=center,
        stance=stance,
        item_window=item_window,
        event_item=item,
        event_time=moment,
        event_slot=event_slot,
        slot_user=slot_user,
        slot_window=slot_window,
        window_slots=np.searchsorted(slot_window, np.arange(num_windows + 1)),
        window_events=np.searchsorted(day, np.arange(num_windows + 1)),
        num_users=tables.num_users,
        start=start,
        hours=hours,
        texts=tables.texts,
        retweet_user=retweet_user,
        retweet_item=retweet_item,
        retweet_window=retweet_window,
    )
