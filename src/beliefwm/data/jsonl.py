"""Reading and writing JSON Lines files (one JSON object per line).

Every file under ``datasets/`` that holds posts, news or raw records is JSONL. The
readers stream line by line, so a multi-gigabyte file never sits in memory.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

type JsonRecord = dict[str, object]


def read_jsonl(path: Path, *, skip_malformed: bool = False) -> Iterator[JsonRecord]:
    """Yield each JSON object in ``path``; blank lines are skipped.

    Args:
        path: The JSONL file.
        skip_malformed: Skip lines that are not a JSON object instead of raising.
            Only for raw downloads: in a processed file a skipped line would shift
            every later row out of line with its embedding and scores.

    Yields:
        One mapping per non-blank line.

    Raises:
        ValueError: If a line is not a JSON object and ``skip_malformed`` is off.
    """
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if not skip_malformed:
                    raise ValueError(f"{path}:{number} is not valid JSON") from error
                logger.debug("Skipping malformed line %d in %s", number, path)
                continue
            if not isinstance(record, dict):
                if not skip_malformed:
                    raise ValueError(f"{path}:{number} is not a JSON object")
                continue
            yield record


def read_raw_files(paths: Iterable[Path]) -> Iterator[JsonRecord]:
    """Yield the JSON objects of several raw downloads in order, skipping malformed lines."""
    for path in paths:
        logger.info("Reading %s", path)
        yield from read_jsonl(path, skip_malformed=True)


def write_jsonl(path: Path, records: Iterable[Mapping[str, object]]) -> int:
    """Write ``records`` to ``path``, one per line, replacing the file atomically.

    The rows go to a hidden temporary file first, which is renamed over ``path``
    only once every row is written, so an interrupted run never leaves a
    truncated file behind.

    Args:
        path: Destination file; its parent directories are created.
        records: The rows to write.

    Returns:
        The number of rows written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    written = 0
    with temp.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False))
            out.write("\n")
            written += 1
    temp.replace(path)
    return written
