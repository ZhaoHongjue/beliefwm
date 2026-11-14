"""Collect news articles that name given people from GDELT's 15-minute GKG files.

GDELT publishes one Global Knowledge Graph file every 15 minutes as a plain
download (no query API, no rate limit). Each row is one article with the people
it names, its page title and its tone. This script streams the files of a
period, keeps the rows that name any of the people (in the person fields, the
list of all names or the title), and writes one JSON line per
article into one file per day: ``time`` (YYYYMMDDHHMMSS, when GDELT saw it),
``domain``, ``url``, ``title``, ``tone`` (GDELT's average tone) and ``people``.
Nothing but the kept rows is stored. Days already written are skipped.

    uv run python scripts/fetch_gdelt_gkg.py --since 2022-06-01 --until 2022-11-14 \
        --out datasets/gdelt/raw/uk2022_articles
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
from datetime import UTC, datetime, timedelta
from pathlib import Path

logger = logging.getLogger("fetch_gdelt_gkg")

BASE = "http://data.gdeltproject.org/gdeltv2"
PEOPLE = ("liz truss", "rishi sunak", "kwasi kwarteng", "boris johnson")
_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)


def quarter(moment: datetime, people: tuple[str, ...]) -> list[dict[str, object]]:
    """The articles of one 15-minute file that name any of ``people``."""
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
        found = [person for person in people if person in named]
        if not found:
            continue
        tone = cells[15].split(",")[0]
        rows.append(
            {
                "time": cells[1],
                "domain": cells[3],
                "url": cells[4],
                "title": html.unescape(title.group(1)).strip() if title else "",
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
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    people = tuple(person.lower() for person in args.people)
    day = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    last = datetime.fromisoformat(args.until).replace(tzinfo=UTC)

    def one(moment: datetime) -> list[dict[str, object]]:
        return quarter(moment, people)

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
