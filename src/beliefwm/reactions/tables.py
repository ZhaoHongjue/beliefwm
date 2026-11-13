"""Reaction tables of a Twitter export: items, and who did what to them.

An *item* is a tweet with its own text: an original tweet, a reply or a quote. A
plain retweet has no text of its own; it becomes an *event* on the item it
repeats. Every event says that a user, at a time, did one thing to one item:

* ``POST``     the user wrote the item;
* ``RETWEET``  the user repeated it unchanged (an endorsement);
* ``REPLY``    the user's own item answers this one;
* ``QUOTE``    the user's own item quotes this one;
* ``RETWEET_UNTIMED``  a retweet known only from a crawled list of retweeters,
  stamped with the item's own time.

The COLING'25 exports name the repeated, answered or quoted tweet in a
``reference`` field (``{"type": ..., "id": ...}``). Exports without it mark a
retweet only by its text, ``RT @name: <start of the tweet>``; those are matched
to the item whose text starts the same way.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

POST: Final = 0
RETWEET: Final = 1
REPLY: Final = 2
QUOTE: Final = 3
RETWEET_UNTIMED: Final = 4
ENDORSEMENTS: Final = (POST, RETWEET, RETWEET_UNTIMED)

ORIGINAL_ITEM: Final = 0
REPLY_ITEM: Final = 1
QUOTE_ITEM: Final = 2

# Characters of a tweet's text that identify it when a retweet quotes its start.
PREFIX_LENGTH: Final = 50
_RETWEET_TEXT: Final = re.compile(r"RT @\w+: (.*)", re.DOTALL)
_SPACES: Final = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ReactionTables:
    """Items and events of one corpus; users and items are numbered from zero.

    Attributes:
        item_ids: Tweet id of every item.
        item_author: User index of the author, -1 when the author has no event.
        item_time: Posting time, seconds since the epoch.
        item_kind: ``ORIGINAL_ITEM``, ``REPLY_ITEM`` or ``QUOTE_ITEM``.
        item_parent: Item answered or quoted, -1 when unknown.
        item_conversation: Dense index of the item's conversation.
        item_language: Language tag of the export.
        texts: Text of every item.
        user_ids: Platform id of every user.
        event_user: User of every event.
        event_item: Item of every event.
        event_time: Time of every event, seconds since the epoch.
        event_kind: ``POST``, ``RETWEET``, ``REPLY``, ``QUOTE`` or ``RETWEET_UNTIMED``.
    """

    item_ids: NDArray[np.str_]
    item_author: NDArray[np.int64]
    item_time: NDArray[np.float64]
    item_kind: NDArray[np.int8]
    item_parent: NDArray[np.int64]
    item_conversation: NDArray[np.int64]
    item_language: NDArray[np.str_]
    texts: tuple[str, ...]
    user_ids: NDArray[np.str_]
    event_user: NDArray[np.int64]
    event_item: NDArray[np.int64]
    event_time: NDArray[np.float64]
    event_kind: NDArray[np.int8]

    @property
    def num_items(self) -> int:
        """Number of items."""
        return len(self.texts)

    @property
    def num_users(self) -> int:
        """Number of users."""
        return int(self.user_ids.shape[0])

    def endorsements(self) -> NDArray[np.bool_]:
        """Mask of the events that endorse their item (posting it or retweeting it)."""
        return np.isin(self.event_kind, ENDORSEMENTS)

    def save(self, directory: Path) -> None:
        """Write the tables to ``directory`` (``tables.npz`` and ``texts.jsonl``)."""
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "texts"
        }
        np.savez(directory / "tables.npz", **arrays)
        lines = "\n".join(json.dumps(text) for text in self.texts)
        (directory / "texts.jsonl").write_text(lines, encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> ReactionTables:
        """Read tables written by :meth:`save`.

        Raises:
            FileNotFoundError: If ``directory`` holds no tables.
        """
        with np.load(directory / "tables.npz") as arrays:
            fields = {name: arrays[name] for name in arrays.files}
        with (directory / "texts.jsonl").open(encoding="utf-8") as lines:
            texts = tuple(json.loads(line) for line in lines)
        return cls(texts=texts, **fields)


def _field(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    return "" if value is None else str(value)


def _timestamp(record: Mapping[str, object]) -> float:
    return datetime.fromisoformat(_field(record, "created_at").replace("Z", "+00:00")).timestamp()


def _reference(record: Mapping[str, object]) -> tuple[str, str]:
    """The kind of tweet a record is, and the tweet it points at ("" when none)."""
    reference = record.get("reference")
    if isinstance(reference, Mapping):
        return str(reference.get("type")), str(reference.get("id"))
    if _field(record, "text").startswith("RT @"):
        return "retweeted_text", ""
    if record.get("in_reply_to_user_id"):
        return "replied_to", ""
    return "original", ""


def _prefix(text: str) -> str:
    return _SPACES.sub(" ", text.replace("…", "")).strip()[:PREFIX_LENGTH]


def build_tables(
    tweets: Iterable[Mapping[str, object]],
    *,
    since: float,
    until: float,
    retweeters: Iterable[tuple[str, str]] = (),
) -> ReactionTables:
    """Build the reaction tables of an export.

    Every tweet with its own text becomes an item, whenever it was posted, so
    that later reactions find it; only events in ``[since, until)`` are kept.

    Args:
        tweets: Tweet records with ``id``, ``author_id``, ``created_at``, ``text``
            and, optionally, ``lang``, ``conversation_id``, ``in_reply_to_user_id``
            and ``reference``.
        since: Start of the event period, seconds since the epoch.
        until: End of the event period (exclusive).
        retweeters: ``(user id, tweet id)`` pairs from a crawled list of who
            retweeted what; they carry no time.

    Returns:
        The tables.
    """
    records = list(tweets)
    kinds = [_reference(record) for record in records]
    items: dict[str, int] = {}
    conversations: dict[str, int] = {}
    rows: list[tuple[str, str, float, int, str, int, str]] = []
    for record, (kind, _) in zip(records, kinds, strict=True):
        tweet = _field(record, "id")
        if kind in ("retweeted", "retweeted_text") or tweet in items:
            continue
        items[tweet] = len(rows)
        conversation = conversations.setdefault(
            _field(record, "conversation_id") or tweet, len(conversations)
        )
        item_kind = {"replied_to": REPLY_ITEM, "quoted": QUOTE_ITEM}.get(kind, ORIGINAL_ITEM)
        rows.append(
            (
                tweet,
                _field(record, "author_id"),
                _timestamp(record),
                item_kind,
                _field(record, "text"),
                conversation,
                _field(record, "lang"),
            )
        )
    prefixes: dict[str, int] = {}
    for index, row in enumerate(rows):
        prefixes.setdefault(_prefix(row[4]), index)

    users: dict[str, int] = {}
    events: list[tuple[int, int, float, int]] = []
    parents = np.full(len(rows), -1, dtype=np.int64)
    for record, (kind, target) in zip(records, kinds, strict=True):
        moment = _timestamp(record)
        own = items.get(_field(record, "id"), -1)
        parent = items.get(target, -1)
        if kind in ("replied_to", "quoted") and own >= 0 and parent != own:
            parents[own] = parent
        if not since <= moment < until:
            continue
        user = users.setdefault(_field(record, "author_id"), len(users))
        if kind == "retweeted":
            if parent >= 0:
                events.append((user, parent, moment, RETWEET))
        elif kind == "retweeted_text":
            match = _RETWEET_TEXT.match(_field(record, "text"))
            repeated = prefixes.get(_prefix(match.group(1))) if match else None
            if repeated is not None:
                events.append((user, repeated, moment, RETWEET))
        else:
            events.append((user, own, moment, POST))
            if parents[own] >= 0:
                reaction = QUOTE if kind == "quoted" else REPLY
                events.append((user, int(parents[own]), moment, reaction))
    for user_id, tweet in retweeters:
        item = items.get(tweet, -1)
        if item >= 0 and since <= rows[item][2] < until:
            events.append(
                (users.setdefault(user_id, len(users)), item, rows[item][2], RETWEET_UNTIMED)
            )

    user_ids = np.array(list(users), dtype=np.str_)
    return ReactionTables(
        item_ids=np.array([row[0] for row in rows], dtype=np.str_),
        item_author=np.array([users.get(row[1], -1) for row in rows], dtype=np.int64),
        item_time=np.array([row[2] for row in rows], dtype=np.float64),
        item_kind=np.array([row[3] for row in rows], dtype=np.int8),
        item_parent=parents,
        item_conversation=np.array([row[5] for row in rows], dtype=np.int64),
        item_language=np.array([row[6] for row in rows], dtype=np.str_),
        texts=tuple(row[4] for row in rows),
        user_ids=user_ids,
        event_user=np.array([event[0] for event in events], dtype=np.int64),
        event_item=np.array([event[1] for event in events], dtype=np.int64),
        event_time=np.array([event[2] for event in events], dtype=np.float64),
        event_kind=np.array([event[3] for event in events], dtype=np.int8),
    )
