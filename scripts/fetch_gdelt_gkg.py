"""Collect news articles that name given people from GDELT's 15-minute GKG files.

GDELT publishes one Global Knowledge Graph file every 15 minutes as a plain
download (no query API, no rate limit). Each row is one article with the people
it names, its page title and its tone. This script streams the files of a
period, keeps the rows that name any of the people (in the person fields, the
list of all names or the title) or, with ``--title``, the rows whose title
matches a pattern (from the outlets of ``--domains`` when given; a title that
matches ``--title-anywhere`` is kept from any outlet), and writes one JSON line per
article into one file per day: ``time`` (YYYYMMDDHHMMSS, when GDELT saw it),
``domain``, ``url``, ``title``, ``tone`` (GDELT's average tone) and ``people``.
Nothing but the kept rows is stored. Days already written are skipped.

    uv run python scripts/fetch_gdelt_gkg.py --since 2022-06-01 --until 2022-11-14 \
        --out datasets/gdelt/raw/uk2022_articles
    uv run python scripts/fetch_gdelt_gkg.py --since 2022-04-29 --until 2022-12-25 \
        --title 'russia|ukrain|putin|kremlin|zelensk' --title-anywhere 'russophob' \
        --domains reuters.com rt.com kyivindependent.com \
        --out datasets/gdelt/raw/russia2022_articles
"""

from __future__ import annotations

import argparse
import html
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

logger = logging.getLogger("fetch_gdelt_gkg")

BASE = "http://data.gdeltproject.org/gdeltv2"
PEOPLE = ("liz truss", "rishi sunak", "kwasi kwarteng", "boris johnson")
_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Wanted:
    """Which articles are kept.

    Attributes:
        people: Lower-case names; an article naming one is kept (unused with ``title``).
        title: Pattern a title must match, instead of the names.
        domains: With ``title``: only these outlets; empty for all.
        anywhere: A title matching this is kept whatever the outlet.
    """

    people: tuple[str, ...]
    title: re.Pattern[str] | None = None
    domains: frozenset[str] = frozenset()
    anywhere: re.Pattern[str] | None = None

    def match(self, named: str, title: str, domain: str) -> list[str] | None:
        """The names or words that make an article wanted, None when it is not."""
        if self.title is None:
            return [person for person in self.people if person in named] or None
        if self.anywhere is not None and (found := self.anywhere.search(title)):
            return [found.group(0).lower()]
        if self.domains and domain not in self.domains:
            return None
        found = self.title.search(title)
        return [found.group(0).lower()] if found else None


def quarter(moment: datetime, wanted: Wanted) -> list[dict[str, object]]:
    """The articles of one 15-minute file that are wanted."""
    url = f"{BASE}/{moment:%Y%m%d%H%M%S}.gkg.csv.zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code == 404:  # GDELT has gaps
                return []
            time.sleep(5 * (attempt + 1))
        except urllib.error.URLError, TimeoutError, ConnectionError:
            time.sleep(5 * (attempt + 1))
    else:
        logger.warning("%s: gave up", url)
        return []
    archive = zipfile.ZipFile(io.BytesIO(payload))
    text = archive.read(archive.namelist()[0]).decode("utf-8", errors="replace")
    rows: list[dict[str, object]] = []
    for line in text.split("\n"):
        cells = line.split("\t")
        if len(cells) < 27:
            continue
        title = _TITLE.search(cells[26])
        # GDELT's person fields miss some names (Liz Truss, Rishi Sunak in 2022);
        # its list of all proper names and the page title have them.
        named = ";".join((cells[11], cells[12], cells[23], title.group(1) if title else "")).lower()
        headline = html.unescape(title.group(1)).strip() if title else ""
        found = wanted.match(named, headline, cells[3])
        if found is None:
            continue
        tone = cells[15].split(",")[0]
        rows.append(
            {
                "time": cells[1],
                "domain": cells[3],
                "url": cells[4],
                "title": headline,
                "tone": float(tone) if tone else None,
                "people": found,
            }
        )
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--until", required=True, help="day after the last, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", nargs="+", default=list(PEOPLE))
    parser.add_argument("--title", default="", help="pattern of the titles to keep")
    parser.add_argument("--domains", nargs="*", default=[], help="with --title: these outlets only")
    parser.add_argument("--title-anywhere", default="", help="pattern kept from any outlet")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = Wanted(
        people=tuple(person.lower() for person in args.people),
        title=re.compile(args.title, re.IGNORECASE) if args.title else None,
        domains=frozenset(args.domains),
        anywhere=re.compile(args.title_anywhere, re.IGNORECASE) if args.title_anywhere else None,
    )
    day = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    last = datetime.fromisoformat(args.until).replace(tzinfo=UTC)

    def one(moment: datetime) -> list[dict[str, object]]:
        return quarter(moment, wanted)

    with ThreadPoolExecutor(args.workers) as pool:
        while day < last:
            path = args.out / f"{day:%Y%m%d}.jsonl"
            if not path.exists():
                moments = [day + timedelta(minutes=15 * step) for step in range(96)]
                rows = [row for part in pool.map(one, moments) for row in part]
                partial = path.with_suffix(".part")
                partial.write_text("".join(json.dumps(row) + "\n" for row in rows))
                partial.rename(path)
                logger.info("%s: %d articles", path.name, len(rows))
            day += timedelta(days=1)


if __name__ == "__main__":
    main()
