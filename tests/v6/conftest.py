from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from beliefwm.reactions.tables import ORIGINAL_ITEM, POST, RETWEET, ReactionTables
from beliefwm.v6.data import Corpus, load_corpus

START = 1654041600.0  # 2022-06-01T00:00:00Z
HOUR = 3600.0


def write_corpus(directory: Path, *, users: int = 40, items: int = 60, days: int = 6) -> None:
    """A small corpus of two camps: each user retweets items of their own camp all day long."""
    rng = np.random.default_rng(0)
    camp_of_item = np.arange(items) % 2
    camp_of_user = np.arange(users) % 2
    direction = np.zeros((2, 8))
    direction[0, 0] = direction[1, 1] = 1.0
    embeddings = direction[camp_of_item] + 0.1 * rng.normal(size=(items, 8)) + 0.5
    event_user, event_item, event_time, event_kind = [], [], [], []
    for user in range(users):
        own = np.flatnonzero(camp_of_item == camp_of_user[user])
        for moment in np.sort(rng.uniform(0, days * 24 * HOUR, size=40)):
            event_user.append(user)
            event_item.append(int(rng.choice(own)))
            event_time.append(START + moment)
            event_kind.append(RETWEET if rng.random() < 0.8 else POST)
    tables = ReactionTables(
        item_ids=np.array([str(i) for i in range(items)]),
        item_author=np.arange(items) % users,
        item_time=np.full(items, START - HOUR),
        item_kind=np.full(items, ORIGINAL_ITEM, dtype=np.int8),
        item_parent=np.full(items, -1),
        item_conversation=np.arange(items),
        item_language=np.array(["en"] * (items - 1) + ["fr"]),
        texts=tuple(f"item {i} #camp{camp_of_item[i]}" for i in range(items)),
        user_ids=np.array([str(u) for u in range(users)]),
        event_user=np.array(event_user),
        event_item=np.array(event_item),
        event_time=np.array(event_time),
        event_kind=np.array(event_kind, dtype=np.int8),
    )
    tables.save(directory / "tables")
    np.save(directory / "emb_Qwen3-Embedding-0.6B.npy", embeddings.astype(np.float16))
    stance = np.where(camp_of_item == 0, -0.5, 0.5)
    stance[::7] = np.nan
    np.save(directory / "llm_stance.npy", stance)


@pytest.fixture(scope="session")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    directory = tmp_path_factory.mktemp("corpus")
    write_corpus(directory)
    return load_corpus(directory, start=START, center_before_day=4, hours=6)
