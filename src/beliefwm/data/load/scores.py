"""Reading LLM stance scores of a dataset's posts.

An LLM rated every post's stance toward the dataset's topic. Each model's result
is a score store at ``datasets/<name>/scores/<stem>/<topic>/<model>/merged/``,
row-aligned with the processed file ``<stem>.jsonl``:

* ``score.npy``        -- ``(N,)`` float32 signed stance in ``[-1, 1]``
* ``rating.npy``       -- ``(N,)`` float32 expected rating on the prompt's digit scale
* ``confidence.npy``   -- ``(N,)`` float32 probability the model put on digit answers
* ``distribution.npy`` -- ``(N, R)`` float16 probability of each rating
* ``summary.json``     -- model, topic, scale, prompt and provenance

The ``shard_*`` directories next to ``merged`` are pieces of the scoring run and
are not read here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

SCORE_FILE: Final = "score.npy"
RATING_FILE: Final = "rating.npy"
CONFIDENCE_FILE: Final = "confidence.npy"
DISTRIBUTION_FILE: Final = "distribution.npy"
SUMMARY_FILE: Final = "summary.json"
MERGED_DIR: Final = "merged"


@dataclass(frozen=True, slots=True)
class ScoreStore:
    """One model's scores of every post.

    Attributes:
        directory: The ``merged`` directory.
        score: ``(N,)`` signed stance in ``[-1, 1]``.
        rating: ``(N,)`` expected rating.
        confidence: ``(N,)`` probability mass on digit answers.
        distribution: ``(N, R)`` per-rating probabilities.
        model: The scoring model's id (``"unknown"`` without a summary).
        topic: The topic scored (``"unknown"`` without a summary).
    """

    directory: Path
    score: NDArray[np.float32]
    rating: NDArray[np.float32]
    confidence: NDArray[np.float32]
    distribution: NDArray[np.float16]
    model: str
    topic: str

    @classmethod
    def load(cls, directory: Path, *, mmap: bool = True) -> ScoreStore:
        """Load the score store in ``directory``.

        Raises:
            ValueError: If the arrays disagree on the number of rows.
        """
        mode: Literal["r"] | None = "r" if mmap else None
        summary_path = directory / SUMMARY_FILE
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        )
        store = cls(
            directory=directory,
            score=np.load(directory / SCORE_FILE, mmap_mode=mode),
            rating=np.load(directory / RATING_FILE, mmap_mode=mode),
            confidence=np.load(directory / CONFIDENCE_FILE, mmap_mode=mode),
            distribution=np.load(directory / DISTRIBUTION_FILE, mmap_mode=mode),
            model=str(summary.get("model", "unknown")),
            topic=str(summary.get("topic", "unknown")),
        )
        sizes = {
            store.score.size,
            store.rating.size,
            store.confidence.size,
            store.distribution.shape[0],
        }
        if len(sizes) != 1:
            raise ValueError(f"{directory}: score arrays differ in length")
        return store

    @property
    def count(self) -> int:
        """Number of scored posts."""
        return int(self.score.size)


def find_score_stores(topic_dir: Path) -> dict[str, Path]:
    """The finished score stores under one topic directory, keyed by model slug.

    Args:
        topic_dir: ``datasets/<name>/scores/<stem>/<topic>``.

    Returns:
        ``{model slug: merged directory}`` for every model with a ``merged`` store,
        sorted by slug; empty when the directory does not exist.
    """
    return {
        merged.parent.name: merged
        for merged in sorted(topic_dir.glob(f"*/{MERGED_DIR}"))
        if (merged / SCORE_FILE).is_file()
    }


def load_scores(
    topic_dir: Path, *, models: list[str] | None = None, expected_rows: int | None = None
) -> dict[str, NDArray[np.float64]]:
    """Each model's signed stance per post, checked to cover the same rows.

    Args:
        topic_dir: ``datasets/<name>/scores/<stem>/<topic>``.
        models: Model slugs to read; ``None`` reads every finished store.
        expected_rows: The processed file's row count, when the caller knows it.

    Returns:
        ``{model slug: (N,) float64 scores}``.

    Raises:
        FileNotFoundError: If a requested model has no finished store, or none exists.
        ValueError: If the stores differ in length or from ``expected_rows``.
    """
    stores = find_score_stores(topic_dir)
    wanted = sorted(stores) if models is None else models
    missing = [model for model in wanted if model not in stores]
    if missing or not wanted:
        raise FileNotFoundError(
            f"no finished score store for {missing or 'any model'} in {topic_dir}"
        )
    scores = {
        model: np.asarray(ScoreStore.load(stores[model]).score, dtype=np.float64)
        for model in wanted
    }
    sizes = {model: values.size for model, values in scores.items()}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"score stores in {topic_dir} cover different row counts: {sizes}")
    if expected_rows is not None and next(iter(sizes.values())) != expected_rows:
        raise ValueError(f"score stores cover {sizes}, the processed file has {expected_rows} rows")
    return scores
