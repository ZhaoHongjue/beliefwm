"""A catalog dataset's news feed, windowed like its population series."""

from __future__ import annotations

from pathlib import Path

from beliefwm.data.catalog import DATASETS_ROOT, DatasetSpec
from beliefwm.data.load.news import read_reactions
from beliefwm.news.windows import NewsWindows, window_news
from beliefwm.population.series import PopulationSeries


def load_news(
    spec: DatasetSpec, feed: str, series: PopulationSeries, *, root: Path = DATASETS_ROOT
) -> NewsWindows:
    """The feed called ``feed`` pooled over the series' windows.

    Raises:
        KeyError: If the dataset has no such feed.
        FileNotFoundError: If the feed's reaction file is missing.
    """
    path = root / spec.news_feed(feed).path
    return window_news(read_reactions(path), series.starts, series.window_seconds)
