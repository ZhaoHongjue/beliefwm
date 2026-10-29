"""Building a Reddit dataset from Arctic Shift comment downloads.

The ``ukpolitics``, ``ukpolitics2019`` and ``unitedkingdom`` datasets were paged
out of the Arctic Shift API as comment objects (``id``, ``created_utc``,
``author``, ``body``), in several overlapping download files. Building one:

1. reads every file, keeping the first copy of each comment ``id``;
2. keeps comments inside the period that survive :class:`RedditCleaning`;
3. keeps a uniform sample of one comment in ``sample_every``, chosen by the MD5
   hash of the id -- deterministic, so a rebuild picks the same comments;
4. sorts by time (then author, then text).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from beliefwm.data.build.cleaning import RawPost, RedditCleaning, clean_posts
from beliefwm.data.jsonl import read_raw_files
from beliefwm.data.load.posts import Post, parse_time

DEFAULT_RULE: Final = RedditCleaning()


def read_comment(record: Mapping[str, object]) -> tuple[str, RawPost] | None:
    """The ``(id, raw post)`` of one comment, or ``None`` without an id or time."""
    comment_id, created = record.get("id"), record.get("created_utc")
    if not isinstance(comment_id, str):
        return None
    if isinstance(created, bool) or not isinstance(created, int | str):
        return None
    try:
        moment = datetime.fromtimestamp(int(created), tz=UTC)
    except ValueError:
        return None
    author, body = record.get("author"), record.get("body")
    return comment_id, RawPost(
        moment=moment,
        userid=author if isinstance(author, str) else "",
        text=body if isinstance(body, str) else "",
    )


def in_sample(comment_id: str, every: int) -> bool:
    """Whether a comment belongs to the uniform one-in-``every`` sample."""
    return int(hashlib.md5(comment_id.encode()).hexdigest(), 16) % every == 0


def iter_sampled_comments(paths: Iterable[Path], every: int) -> Iterator[RawPost]:
    """Yield each distinct comment in the one-in-``every`` sample, in download order."""
    seen: set[str] = set()
    for record in read_raw_files(paths):
        read = read_comment(record)
        if read is None or read[0] in seen:
            continue
        seen.add(read[0])
        if in_sample(read[0], every):
            yield read[1]


def build_reddit_posts(
    paths: Iterable[Path],
    *,
    since: datetime,
    until: datetime,
    sample_every: int,
    rule: RedditCleaning = DEFAULT_RULE,
) -> list[Post]:
    """The cleaned, sampled, time-sorted posts of a Reddit dataset.

    Args:
        paths: Arctic Shift comment downloads, in the order they are read.
        since: First moment kept.
        until: First moment no longer kept.
        sample_every: Keep one comment in this many.
        rule: The cleaning rule.

    Returns:
        The posts, sorted by time, then author, then text.
    """
    comments = iter_sampled_comments(paths, sample_every)
    posts = list(clean_posts(comments, rule, since=since, until=until))
    posts.sort(key=lambda post: (parse_time(post.time), post.userid, post.text))
    return posts
