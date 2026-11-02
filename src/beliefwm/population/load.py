"""A catalog dataset's population series in one call.

The post times and author codes come from the embedding store, the stance from
every finished LLM score store (pooled by rank), and the class split from the
gold set's ``random`` stratum when the dataset has one.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from beliefwm.data.catalog import DATASETS_ROOT, DatasetSpec
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.data.load.scores import load_scores
from beliefwm.data.load.windows import parse_duration
from beliefwm.labeling.gold import read_gold
from beliefwm.population.calibration import ensemble_scores, gold_target_shares
from beliefwm.population.series import DEFAULT_MIN_USERS, PopulationSeries, build_series

logger = logging.getLogger(__name__)


def load_post_stances(
    spec: DatasetSpec,
    *,
    models: list[str] | None = None,
    since: datetime | None = None,
    root: Path = DATASETS_ROOT,
) -> NDArray[np.float64]:
    """Every post's pooled stance score, aligned with the embedding store's rows.

    The scorers are rank-pooled over the posts kept, so a post's value depends
    on which posts ``since`` keeps; dropped posts are NaN.

    Args:
        spec: The dataset.
        models: Scoring models to pool; ``None`` pools every finished store.
        since: Drop posts before this moment.
        root: The datasets root.

    Raises:
        FileNotFoundError: If the dataset has no embedding or score store.
        ValueError: If the stores do not cover the same posts.
    """
    store = EmbeddingStore.load(spec.embeddings_dir(root))
    scores = load_scores(spec.scores_dir(root), models=models, expected_rows=store.count)
    keep = np.ones(store.count, dtype=np.bool_)
    if since is not None:
        keep = store.times >= int(since.timestamp())
    stances = np.full(store.count, np.nan, dtype=np.float64)
    stances[keep] = ensemble_scores([values[keep] for values in scores.values()])
    return stances


def load_series(
    spec: DatasetSpec,
    window: str,
    *,
    models: list[str] | None = None,
    min_users: int = DEFAULT_MIN_USERS,
    since: datetime | None = None,
    root: Path = DATASETS_ROOT,
) -> PopulationSeries:
    """Build a dataset's population series.

    Args:
        spec: The dataset.
        window: Window width, e.g. ``"3h"`` or ``"1d"``.
        models: Scoring models to pool; ``None`` pools every finished store.
        min_users: Drop windows with fewer authors.
        since: Drop posts before this moment; the first window starts at the
            earliest post kept. ruwar needs ``utc_date("2022-01-01")``: its
            corpus holds a few back-filled posts from as early as 2009.
        root: The datasets root.

    Raises:
        FileNotFoundError: If the dataset has no embedding or score store.
        ValueError: If the stores do not cover the same posts.
    """
    store = EmbeddingStore.load(spec.embeddings_dir(root))
    stances = load_post_stances(spec, models=models, since=since, root=root)
    gold_path = spec.gold_path(root)
    target = gold_target_shares(read_gold(gold_path)) if gold_path.is_file() else None
    if target is None:
        logger.warning("%s has no gold set; the classes split the corpus in thirds", spec.name)
    keep = np.ones(store.count, dtype=np.bool_)
    if since is not None:
        keep = store.times >= int(since.timestamp())
    return build_series(
        store.times[keep],
        store.userid_codes[keep],
        stances[keep],
        parse_duration(window),
        target_shares=target,
        min_users=min_users,
    )
