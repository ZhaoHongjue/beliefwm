"""Cutting a time-stamped dataset into fixed-width time windows.

A post at epoch second ``t`` falls in window ``(t - origin) // width``. Windows
come out oldest first as row indices, so callers read only the rows they need
from a memory-mapped array. Empty windows are skipped; their indices are missing
from the sequence.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

_UNIT_SECONDS: Final[dict[str, int]] = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_DURATION_RE: Final = re.compile(r"\s*(\d+)\s*([smhdw])\s*", re.IGNORECASE)


def parse_duration(text: str) -> int:
    """Seconds in a duration such as ``"12h"``, ``"30m"`` or ``"1d"``.

    Raises:
        ValueError: If ``text`` is not a positive whole number followed by
            ``s``, ``m``, ``h``, ``d`` or ``w``.
    """
    match = _DURATION_RE.fullmatch(text)
    if match is None or int(match.group(1)) == 0:
        raise ValueError(f"invalid duration {text!r} (expected e.g. '1h', '30m', '2d')")
    return int(match.group(1)) * _UNIT_SECONDS[match.group(2).lower()]


@dataclass(frozen=True, slots=True)
class WindowSlice:
    """One time window as row indices.

    Attributes:
        index: Window number counted from the origin (0 is the first window).
        start: Inclusive start, epoch seconds.
        end: Exclusive end, epoch seconds.
        rows: Ascending row indices of the posts in the window.
    """

    index: int
    start: int
    end: int
    rows: NDArray[np.int64]

    @property
    def count(self) -> int:
        """Number of posts in the window."""
        return int(self.rows.size)


def iter_windows(
    times: NDArray[np.int64], width: str | int, origin: int | None = None
) -> Iterator[WindowSlice]:
    """Yield the non-empty windows of ``times``, oldest first.

    Args:
        times: Epoch seconds, one per row, in any order.
        width: Window width, as seconds or a duration such as ``"1d"``.
        origin: Start of window 0 in epoch seconds; defaults to the earliest time.

    Raises:
        ValueError: If ``width`` is not positive.
    """
    seconds = parse_duration(width) if isinstance(width, str) else width
    if seconds <= 0:
        raise ValueError(f"window width must be positive, got {seconds}")
    if times.size == 0:
        return
    base = int(times.min()) if origin is None else origin
    bins = (times - base) // seconds
    order = np.argsort(bins, kind="stable")
    sorted_bins = bins[order]
    # Split the time-sorted row order wherever the window number changes.
    cuts = np.flatnonzero(np.diff(sorted_bins)) + 1
    for first, rows in zip(np.concatenate(([0], cuts)), np.split(order, cuts), strict=True):
        index = int(sorted_bins[first])
        start = base + index * seconds
        yield WindowSlice(index=index, start=start, end=start + seconds, rows=np.sort(rows))
