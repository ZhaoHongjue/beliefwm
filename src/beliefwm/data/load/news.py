"""Reading a dataset's news: article chunks and per-article reaction signals.

Two kinds of news file sit under ``datasets/<name>/news/``:

* ``<name>_news.jsonl`` -- COLING'25 article chunks in post form
  (:class:`NewsChunk`: ``time``, outlet as ``userid``, ``text``, ``url``, ``chunk``).
* ``*_reactions.jsonl`` -- one :class:`NewsReaction` per article or per day: the
  signal the world model takes as its action. For COLING news an LLM read each
  article and rated the expected opinion shift (``direction``, -3..3) and how much
  people would talk about it (``attention``, 1..5). For GDELT, each row is one day
  with ``direction`` 0 and ``attention`` 1 + that day's UK coverage, so it carries
  volume only.

Downstream an article weighs ``attention - 1``: a rating of 1 ("nobody talks
about it") contributes nothing.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from beliefwm.data.jsonl import read_jsonl


@dataclass(frozen=True, slots=True)
class NewsChunk:
    """One chunk of a news article, shaped like a post.

    Attributes:
        time: Publication time, ISO 8601 in UTC.
        userid: The outlet's site name.
        text: Article title followed by this chunk's text.
        url: Article URL; with ``chunk`` it identifies the chunk.
        chunk: Position of the chunk within its article.
    """

    time: str
    userid: str
    text: str
    url: str
    chunk: int

    def to_dict(self) -> dict[str, object]:
        """The JSON row for this chunk."""
        return {
            "time": self.time,
            "userid": self.userid,
            "text": self.text,
            "url": self.url,
            "chunk": self.chunk,
        }


@dataclass(frozen=True, slots=True)
class NewsReaction:
    """The reaction signal of one article (or one day of coverage).

    Attributes:
        url: Article URL, or ``gdelt:YYYYMMDD`` for a GDELT day.
        time: Publication time, ISO 8601 in UTC.
        direction: Expected opinion shift; ``nan`` when the LLM gave no rating.
        attention: Expected attention, at least 1; ``nan`` when unrated.
    """

    url: str
    time: str
    direction: float
    attention: float

    @property
    def rated(self) -> bool:
        """Whether both ratings are finite numbers."""
        return math.isfinite(self.direction) and math.isfinite(self.attention)

    def to_dict(self) -> dict[str, object]:
        """The JSON row for this reaction."""
        return {
            "url": self.url,
            "time": self.time,
            "direction": self.direction,
            "attention": self.attention,
        }


def _number(value: object) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return math.nan


def read_news_chunks(path: Path) -> Iterator[NewsChunk]:
    """Yield the article chunks of a ``<name>_news.jsonl`` file in row order.

    Raises:
        ValueError: If a row lacks one of the five fields.
    """
    for record in read_jsonl(path):
        time, site, text = record.get("time"), record.get("userid"), record.get("text")
        url, chunk = record.get("url"), record.get("chunk")
        if not (
            isinstance(time, str)
            and isinstance(site, str)
            and isinstance(text, str)
            and isinstance(url, str)
            and isinstance(chunk, int)
        ):
            raise ValueError(f"{path} has a malformed news chunk: {record}")
        yield NewsChunk(time=time, userid=site, text=text, url=url, chunk=chunk)


def read_reactions(path: Path) -> list[NewsReaction]:
    """Read every row of a ``*_reactions.jsonl`` file.

    A missing or non-numeric rating is read as ``nan`` (see :attr:`NewsReaction.rated`).

    Raises:
        ValueError: If a row lacks a string ``url`` or ``time``.
    """
    reactions: list[NewsReaction] = []
    for record in read_jsonl(path):
        url, time = record.get("url"), record.get("time")
        if not (isinstance(url, str) and isinstance(time, str)):
            raise ValueError(f"{path} has a reaction without url/time: {record}")
        reactions.append(
            NewsReaction(
                url=url,
                time=time,
                direction=_number(record.get("direction")),
                attention=_number(record.get("attention")),
            )
        )
    return reactions
