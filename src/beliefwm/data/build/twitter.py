"""Reading COLING'25 tweets (the source of ``uk_liz_truss`` and ``russophobia``).

The COLING'25 corpora ship as pickled pandas DataFrames of Twitter API v2 tweets.
They were exported once to JSONL tweet objects (``id``, ``author_id``, ISO 8601
``created_at``, ``text``, plus reference and URL fields); this module reads that
export. ``uk_liz_truss`` uses the export without plain retweets, whose text is
another author's words.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from beliefwm.data.build.cleaning import RawPost
from beliefwm.data.jsonl import read_raw_files
from beliefwm.data.load.posts import parse_time


def read_tweet(record: Mapping[str, object]) -> RawPost | None:
    """The raw post in one tweet object, or ``None`` when it has no author or valid time."""
    author, created, text = record.get("author_id"), record.get("created_at"), record.get("text")
    if isinstance(author, int) and not isinstance(author, bool):
        userid = str(author)
    elif isinstance(author, str) and author.strip():
        userid = author.strip()
    else:
        return None
    if not isinstance(created, str):
        return None
    try:
        moment = parse_time(created)
    except ValueError:
        return None
    return RawPost(moment=moment, userid=userid, text=text if isinstance(text, str) else "")


def iter_tweets(paths: Iterable[Path], *, language: str | None = None) -> Iterator[RawPost]:
    """Yield the raw posts of exported tweet JSONL files in file and line order.

    Args:
        paths: The exported files.
        language: Keep only tweets whose ``lang`` field (Twitter's own tag) is this.
    """
    for record in read_raw_files(paths):
        if language is not None and record.get("lang") != language:
            continue
        post = read_tweet(record)
        if post is not None:
            yield post
