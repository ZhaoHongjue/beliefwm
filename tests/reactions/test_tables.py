from __future__ import annotations

from pathlib import Path

import numpy as np

from beliefwm.reactions.tables import (
    POST,
    QUOTE,
    QUOTE_ITEM,
    REPLY,
    REPLY_ITEM,
    RETWEET,
    RETWEET_UNTIMED,
    ReactionTables,
    build_tables,
)

DAY = 86400.0
START = 1654041600.0  # 2022-06-01T00:00:00Z


def _tweet(tweet: str, author: str, day: int, text: str, **extra: object) -> dict[str, object]:
    stamp = f"2022-06-{day:02d}T12:00:00.000Z"
    return {"id": tweet, "author_id": author, "created_at": stamp, "text": text, **extra}


def _tables() -> ReactionTables:
    tweets = [
        _tweet("1", "ann", 1, "Budget is a disaster", lang="en", conversation_id="1"),
        _tweet(
            "2",
            "bob",
            2,
            "RT @ann: Budget is a disaster",
            reference={"type": "retweeted", "id": "1"},
        ),
        _tweet(
            "3",
            "cat",
            2,
            "No it is not",
            reference={"type": "replied_to", "id": "1"},
            conversation_id="1",
        ),
        _tweet(
            "4",
            "dan",
            3,
            "Look at this",
            reference={"type": "quoted", "id": "3"},
            conversation_id="4",
        ),
        _tweet("5", "eve", 3, "RT @cat: No it is not"),
        _tweet("6", "fay", 20, "Too late to count", conversation_id="6"),
    ]
    return build_tables(
        tweets, since=START, until=START + 10 * DAY, retweeters=[("gus", "1"), ("gus", "404")]
    )


def test_items_are_the_tweets_with_their_own_text() -> None:
    tables = _tables()
    assert tables.item_ids.tolist() == ["1", "3", "4", "6"]
    assert tables.item_kind.tolist() == [0, REPLY_ITEM, QUOTE_ITEM, 0]
    assert tables.item_parent.tolist() == [-1, 0, 1, -1]
    assert tables.item_conversation.tolist() == [0, 0, 1, 2]


def test_events_say_who_did_what() -> None:
    tables = _tables()
    names = tables.user_ids[tables.event_user].tolist()
    found = set(zip(names, tables.event_item.tolist(), tables.event_kind.tolist(), strict=True))
    assert found == {
        ("ann", 0, POST),
        ("bob", 0, RETWEET),
        ("cat", 1, POST),
        ("cat", 0, REPLY),
        ("dan", 2, POST),
        ("dan", 1, QUOTE),
        ("eve", 1, RETWEET),  # matched by the start of the text
        ("gus", 0, RETWEET_UNTIMED),
    }
    assert tables.endorsements().sum() == 6


def test_events_outside_the_period_are_dropped_but_their_items_stay() -> None:
    tables = _tables()
    assert "fay" not in tables.user_ids.tolist()
    assert tables.item_author.tolist() == [0, 2, 3, -1]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    tables = _tables()
    tables.save(tmp_path)
    loaded = ReactionTables.load(tmp_path)
    assert loaded.texts == tables.texts
    assert np.array_equal(loaded.event_item, tables.event_item)
    assert np.array_equal(loaded.user_ids, tables.user_ids)
