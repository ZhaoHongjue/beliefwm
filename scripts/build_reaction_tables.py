"""Build the reaction tables (items and events) of a Twitter export.

    uv run python scripts/build_reaction_tables.py \
        --tweets datasets/uk_liz_truss/raw/liz.20220601-20221113.jsonl \
        --since 2022-06-01 --until 2022-11-14 --out outputs/reactions/uk_liz_truss
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path

from beliefwm.reactions.tables import build_tables

logger = logging.getLogger("build_reaction_tables")


def _records(path: Path) -> Iterator[Mapping[str, object]]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def _retweeters(paths: list[Path]) -> Iterator[tuple[str, str]]:
    """``(user id, tweet id)`` pairs of crawled retweeter lists (JSON arrays of user objects)."""
    for path in paths:
        for entry in json.loads(path.read_text(encoding="utf-8")):
            yield str(entry["id"]), str(entry["retweeted_tweet_id"])


def _moment(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()


def main() -> int:
    """Read the export, build the tables and write them."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tweets", type=Path, required=True, help="JSON lines, one tweet each")
    parser.add_argument("--since", required=True, help="first day of the event period (UTC)")
    parser.add_argument("--until", required=True, help="day after the last day of the event period")
    parser.add_argument("--retweeters", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = build_tables(
        _records(args.tweets),
        since=_moment(args.since),
        until=_moment(args.until),
        retweeters=_retweeters(args.retweeters),
    )
    tables.save(args.out)
    logger.info(
        "Wrote %d items, %d users and %d events to %s",
        tables.num_items,
        tables.num_users,
        tables.event_user.shape[0],
        args.out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
