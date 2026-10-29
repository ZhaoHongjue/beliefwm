"""Building a dataset's news inputs from the two news sources.

* **COLING'25 news** (:func:`select_coling_news`) -- full-text articles from major
  outlets, pre-split into ~660-character chunks, each tagged in ``belong`` with
  the corpus or corpora it was collected for. A dataset keeps the chunks with its
  tag inside its period; the result is later rated by an LLM into reactions.
* **GDELT** (:func:`gdelt_daily_reactions`) -- daily UK coverage volume from the
  GDELT timeline API (one JSON file per downloaded stretch of days). Each day
  becomes one reaction row carrying volume only, either as the raw article
  ``count`` or as the ``share`` of all monitored articles (per 10,000).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

from beliefwm.data.load.news import NewsChunk, NewsReaction
from beliefwm.data.load.posts import parse_time

type GdeltMeasure = Literal["count", "share"]

# GDELT's "norm" is the number of all monitored articles that day; the share is
# scaled per 10,000 so typical values sit in the tens.
GDELT_SHARE_SCALE: Final = 1e4


def _tags(record: Mapping[str, object]) -> set[str]:
    belong = record.get("belong")
    if isinstance(belong, str):
        return {belong}
    if isinstance(belong, list):
        return {tag for tag in belong if isinstance(tag, str)}
    return set()


def read_coling_chunk(record: Mapping[str, object]) -> NewsChunk | None:
    """The chunk in one raw COLING'25 record, or ``None`` when it is unusable.

    The article title is put in front of the chunk text, because a chunk from the
    middle of an article is often unreadable without it.
    """
    published, site, url = record.get("published"), record.get("site"), record.get("url")
    body, title, sequence = record.get("content"), record.get("title"), record.get("chunk_seq")
    if not (isinstance(published, str) and isinstance(site, str) and isinstance(url, str)):
        return None
    if not isinstance(body, str) or not body.strip():
        return None
    try:
        moment = parse_time(published)
    except ValueError:
        return None
    text = f"{title.strip()}. {body.strip()}" if isinstance(title, str) and title else body.strip()
    return NewsChunk(
        time=moment.isoformat(),
        userid=site,
        text=" ".join(text.split()),
        url=url,
        chunk=sequence if isinstance(sequence, int) else 0,
    )


def select_coling_news(
    records: Iterable[Mapping[str, object]],
    tags: Iterable[str],
    since: datetime,
    until: datetime,
) -> list[NewsChunk]:
    """The chunks tagged with any of ``tags`` and published in ``[since, until)``.

    The dump repeats an article for every corpus it was collected for; each
    ``(url, chunk)`` is kept once.

    Returns:
        The chunks sorted by time (stable, so same-time chunks keep input order).
    """
    wanted = set(tags)
    seen: set[tuple[str, int]] = set()
    chunks: list[NewsChunk] = []
    for record in records:
        if not _tags(record) & wanted:
            continue
        chunk = read_coling_chunk(record)
        if chunk is None or (chunk.url, chunk.chunk) in seen:
            continue
        if not since <= parse_time(chunk.time) < until:
            continue
        seen.add((chunk.url, chunk.chunk))
        chunks.append(chunk)
    chunks.sort(key=lambda chunk: parse_time(chunk.time))
    return chunks


def _gdelt_days(timeline: Mapping[str, object]) -> Iterator[tuple[str, float, float]]:
    """``(YYYYMMDD, value, norm)`` for each day of one GDELT timeline response."""
    series = timeline.get("timeline")
    if not isinstance(series, list) or not series or not isinstance(series[0], dict):
        raise ValueError("GDELT response has no timeline series")
    data = series[0].get("data")
    if not isinstance(data, list):
        raise ValueError("GDELT timeline series has no data")
    for row in data:
        if not isinstance(row, dict):
            raise ValueError(f"malformed GDELT row: {row}")
        date, value, norm = row.get("date"), row.get("value"), row.get("norm")
        if not (
            isinstance(date, str)
            and isinstance(value, int | float)
            and isinstance(norm, int | float)
        ):
            raise ValueError(f"malformed GDELT row: {row}")
        yield date[:8], float(value), float(norm)


def gdelt_daily_reactions(files: Iterable[Path], measure: GdeltMeasure) -> list[NewsReaction]:
    """One reaction row per day from GDELT timeline downloads.

    Where downloads overlap, the later file (in the order given) wins for a day.
    Each row is stamped at noon UTC, has ``direction`` 0 and ``attention`` 1 plus
    the day's volume, so that its downstream weight (``attention - 1``) is exactly
    the volume.

    Args:
        files: GDELT timeline JSON files.
        measure: ``"count"`` for the raw article count, ``"share"`` for articles
            per 10,000 monitored articles.

    Returns:
        The rows sorted by day.
    """
    days: dict[str, float] = {}
    for path in files:
        timeline = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(timeline, dict):
            raise ValueError(f"{path} is not a GDELT timeline response")
        for day, value, norm in _gdelt_days(timeline):
            days[day] = value if measure == "count" else GDELT_SHARE_SCALE * value / norm
    return [
        NewsReaction(
            url=f"gdelt:{day}",
            time=f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00:00+00:00",
            direction=0.0,
            attention=1.0 + volume,
        )
        for day, volume in sorted(days.items())
    ]
