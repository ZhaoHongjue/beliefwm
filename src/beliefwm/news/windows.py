"""The LLM's per-article reactions pooled into one pair of numbers per window.

Each article (or GDELT day) carries the LLM's expected opinion shift
(``direction``) and expected attention (at least 1). An article weighs
``attention - 1``, so one the LLM expects nobody to talk about exerts nothing.
Per window:

* **mass** -- ``log(1 + sum of weights)``: how much the window's news would be
  talked about, the participation drive;
* **pressure** -- the weighted mean direction (0 without weighted news).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from beliefwm.data.load.news import NewsReaction


@dataclass(frozen=True, slots=True)
class NewsWindows:
    """The news pooled per window.

    Attributes:
        pressure: ``(K,)`` attention-weighted mean direction (0 without news).
        mass: ``(K,)`` ``log(1 + sum of article weights)``.
    """

    pressure: NDArray[np.float64]
    mass: NDArray[np.float64]


def window_news(
    reactions: Iterable[NewsReaction], starts: NDArray[np.int64], width: int
) -> NewsWindows:
    """Pool the rated articles of each window.

    Args:
        reactions: The feed's articles, in any order.
        starts: ``(K,)`` window starts, epoch seconds, increasing.
        width: Window width in seconds.

    Articles outside every window, or unrated, are dropped.
    """
    starts = starts.astype(np.int64)
    weighted = np.zeros(starts.size, dtype=np.float64)
    total = np.zeros(starts.size, dtype=np.float64)
    for reaction in reactions:
        if not reaction.rated:
            continue
        moment = int(datetime.fromisoformat(reaction.time).timestamp())
        index = int(np.searchsorted(starts, moment, side="right")) - 1
        if index < 0 or moment >= starts[index] + width:
            continue
        weight = max(reaction.attention - 1.0, 0.0)
        weighted[index] += weight * reaction.direction
        total[index] += weight
    pressure = np.divide(weighted, total, out=np.zeros_like(weighted), where=total > 0)
    return NewsWindows(pressure=np.asarray(pressure, dtype=np.float64), mass=np.log1p(total))
