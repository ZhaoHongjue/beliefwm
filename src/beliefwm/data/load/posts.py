"""Reading processed posts: the ``{time, userid, text}`` files every experiment starts from.

Each dataset's ``processed/<stem>.jsonl`` holds one post per line, in a fixed row
order. Row ``i`` of that file is row ``i`` of the dataset's embedding store and of
every score store, so the order must never change once downstream files exist.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from beliefwm.data.jsonl import read_jsonl


@dataclass(frozen=True, slots=True)
class Post:
    """One cleaned post.

    Attributes:
        time: Publication time, ISO 8601 in UTC (e.g. ``2022-06-01T00:04:16+00:00``).
        userid: Author id as given by the platform.
        text: Cleaned post text.
    """

    time: str
    userid: str
    text: str

    def to_dict(self) -> dict[str, object]:
        """The JSON row for this post."""
        return {"time": self.time, "userid": self.userid, "text": self.text}


def parse_time(value: str) -> datetime:
    """Parse an ISO 8601 time into an aware UTC datetime.

    A trailing ``Z`` is accepted, and a time without an offset is taken as UTC.

    Raises:
        ValueError: If ``value`` is not ISO 8601.
    """
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def to_epoch(value: str) -> int:
    """Whole epoch seconds of an ISO 8601 time (fractions are dropped)."""
    return int(parse_time(value).timestamp())


def read_posts(path: Path) -> Iterator[Post]:
    """Yield the posts of a processed file in row order.

    Raises:
        ValueError: If a row lacks ``time``, ``userid`` or ``text``.
    """
    for record in read_jsonl(path):
        time, userid, text = record.get("time"), record.get("userid"), record.get("text")
        if not (isinstance(time, str) and isinstance(userid, str) and isinstance(text, str)):
            raise ValueError(f"{path} has a row without string time/userid/text: {record}")
        yield Post(time=time, userid=userid, text=text)
