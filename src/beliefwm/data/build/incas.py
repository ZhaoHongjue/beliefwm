"""Reading INCAS records (the source of ``texasgun`` and ``ruwar``).

INCAS posts are heterogeneous JSON objects from several platforms. The author is
the anonymised Twitter id when present, otherwise the top-level ``author``; the
text is ``contentText`` (falling back to ``title``); ``timePublished`` is an epoch
offset whose unit (s, ms, us or ns) varies between records.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from beliefwm.data.build.cleaning import RawPost
from beliefwm.data.jsonl import read_raw_files

# A current epoch is ~1.75e9 s, ~1.75e12 ms, ~1.75e15 us, ~1.75e18 ns; these bounds
# pick the divisor that brings a value back to seconds.
_NS_THRESHOLD: Final = 1e17
_US_THRESHOLD: Final = 1e14
_MS_THRESHOLD: Final = 1e11


def _userid(record: Mapping[str, object]) -> str | None:
    attrs = record.get("mediaTypeAttributes")
    if isinstance(attrs, dict):
        twitter = attrs.get("twitterData")
        if isinstance(twitter, dict):
            for key in ("twitterUserId", "twitterAuthorScreenname"):
                value = twitter.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    author = record.get("author")
    if isinstance(author, str) and author.strip():
        return author.strip()
    return None


def _text(record: Mapping[str, object]) -> str:
    for key in ("contentText", "title"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def epoch_to_datetime(value: float) -> datetime | None:
    """Convert an epoch offset in s, ms, us or ns to a UTC datetime.

    Returns:
        The datetime, or ``None`` when ``value`` is not positive or out of range.
    """
    if value <= 0:
        return None
    if value >= _NS_THRESHOLD:
        value /= 1e9
    elif value >= _US_THRESHOLD:
        value /= 1e6
    elif value >= _MS_THRESHOLD:
        value /= 1e3
    try:
        return datetime.fromtimestamp(value, tz=UTC)
    except OverflowError, OSError, ValueError:
        return None


def _moment(record: Mapping[str, object]) -> datetime | None:
    raw = record.get("timePublished")
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int | float):
        return epoch_to_datetime(float(raw))
    if isinstance(raw, str):
        try:
            return epoch_to_datetime(float(raw))
        except ValueError:
            return None
    return None


def read_incas_post(record: Mapping[str, object]) -> RawPost | None:
    """The raw post in one INCAS record, or ``None`` when it has no author or time."""
    userid, moment = _userid(record), _moment(record)
    if userid is None or moment is None:
        return None
    return RawPost(moment=moment, userid=userid, text=_text(record))


def iter_incas_posts(paths: Iterable[Path]) -> Iterator[RawPost]:
    """Yield the raw posts of INCAS JSONL files in file and line order."""
    for record in read_raw_files(paths):
        post = read_incas_post(record)
        if post is not None:
            yield post
