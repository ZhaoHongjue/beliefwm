"""Scoring every post of a dataset, in resumable shards, into a score store.

A dataset of millions of posts is split into contiguous row shards (one per GPU
or GPU pair). Each shard is scored chunk by chunk into memory-mapped arrays and
checkpointed after every chunk, so an interrupted run resumes where it stopped.
Finished shards are then concatenated into the ``merged`` store that
:mod:`beliefwm.data.load.scores` reads. Layout under a dataset's
``scores/<stem>/<topic>/<model>/``::

    shard_0/ ... shard_{n-1}/   one directory per shard (only when n > 1)
    merged/                      the final store; a single shard writes here directly

Every directory holds the four arrays, ``summary.json`` and ``progress.json``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Final, Literal

import numpy as np

from beliefwm.data.load.posts import read_posts
from beliefwm.data.load.scores import (
    CONFIDENCE_FILE,
    DISTRIBUTION_FILE,
    MERGED_DIR,
    RATING_FILE,
    SCORE_FILE,
    SUMMARY_FILE,
    ScoreStore,
)
from beliefwm.labeling.prompts import VARIANTS
from beliefwm.labeling.rating import TopicScore
from beliefwm.labeling.scorer import StanceScorer

logger = logging.getLogger(__name__)

PROGRESS_FILE: Final = "progress.json"
_LOG_EVERY_CHUNKS: Final = 5

type MemMap = np.memmap[tuple[int, ...], np.dtype[np.float32 | np.float16]]


@dataclass(frozen=True, slots=True)
class ShardProgress:
    """Which rows a shard covers and how many are done.

    Attributes:
        start: First dataset row of the shard.
        stop: First dataset row after the shard.
        done: Rows scored so far, counted from ``start``.
    """

    start: int
    stop: int
    done: int

    @property
    def size(self) -> int:
        """Rows in the shard."""
        return self.stop - self.start

    @property
    def complete(self) -> bool:
        """Whether every row of the shard is scored."""
        return self.done >= self.size

    @classmethod
    def read(cls, directory: Path) -> ShardProgress | None:
        """The progress saved in ``directory``, or ``None`` when the shard never started."""
        path = directory / PROGRESS_FILE
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(start=int(raw["start"]), stop=int(raw["stop"]), done=int(raw["done"]))

    def write(self, directory: Path) -> None:
        """Save the progress, replacing the file atomically."""
        temp = directory / f".{PROGRESS_FILE}.tmp"
        temp.write_text(json.dumps(asdict(self)), encoding="utf-8")
        temp.replace(directory / PROGRESS_FILE)


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    """What a score store holds and how it was made; saved as ``summary.json``.

    Attributes:
        topic: Topic key (e.g. ``"liz_truss"``).
        poles: What ``-1`` and ``+1`` mean.
        model: Hugging Face id of the scoring model.
        model_slug: The model's key in :data:`beliefwm.labeling.models.MODELS`.
        source: The processed posts file.
        total_rows: Rows in the processed file.
        rows: ``[start, stop)`` rows this store covers.
        scale: ``[min_rating, max_rating]``.
        prompt_variant: Name of the prompt variant, or ``"custom"``.
        prompt_style: ``"detailed"`` or ``"simple"``.
        include_rules: Whether the decision rules were shown.
        include_examples: Whether the worked examples were shown.
        max_chars: Characters of each post shown to the model.
        backend: The inference engine.
        mean_score: Mean score over the stored rows.
        std_score: Standard deviation of the score.
        mean_confidence: Mean probability on digit tokens.
        created_utc: When the store was finished.
        shards: Number of shards merged (1 when scored in one go).
    """

    topic: str
    poles: dict[str, str]
    model: str
    model_slug: str
    source: str
    total_rows: int
    rows: tuple[int, int]
    scale: tuple[int, int]
    prompt_variant: str
    prompt_style: str
    include_rules: bool
    include_examples: bool
    max_chars: int
    backend: Literal["vllm"]
    mean_score: float
    std_score: float
    mean_confidence: float
    created_utc: str
    shards: int = 1

    def write(self, directory: Path) -> None:
        """Save as ``summary.json`` in ``directory``."""
        (directory / SUMMARY_FILE).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def read(cls, directory: Path) -> ScoreSummary:
        """Read ``summary.json`` from ``directory``."""
        raw = json.loads((directory / SUMMARY_FILE).read_text(encoding="utf-8"))
        raw["rows"], raw["scale"] = tuple(raw["rows"]), tuple(raw["scale"])
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class _ScoreArrays:
    score: MemMap
    rating: MemMap
    confidence: MemMap
    distribution: MemMap

    @classmethod
    def open(cls, directory: Path, rows: int, ratings: int, *, create: bool) -> _ScoreArrays:
        directory.mkdir(parents=True, exist_ok=True)
        mode: Literal["w+", "r+"] = "w+" if create else "r+"

        def array(name: str, shape: tuple[int, ...], dtype: type[np.floating]) -> MemMap:
            opened: MemMap = np.lib.format.open_memmap(
                directory / name, mode=mode, dtype=dtype, shape=shape
            )
            return opened

        return cls(
            score=array(SCORE_FILE, (rows,), np.float32),
            rating=array(RATING_FILE, (rows,), np.float32),
            confidence=array(CONFIDENCE_FILE, (rows,), np.float32),
            distribution=array(DISTRIBUTION_FILE, (rows, ratings), np.float16),
        )

    def put(self, offset: int, scores: list[TopicScore]) -> None:
        rows = slice(offset, offset + len(scores))
        self.score[rows] = [s.score for s in scores]
        self.rating[rows] = [s.rating for s in scores]
        self.confidence[rows] = [s.confidence for s in scores]
        self.distribution[rows] = [s.distribution for s in scores]

    def flush(self) -> None:
        for array in (self.score, self.rating, self.confidence, self.distribution):
            array.flush()


def count_posts(path: Path) -> int:
    """Rows in a processed posts file (non-blank lines)."""
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def shard_bounds(total: int, shard: int, num_shards: int) -> tuple[int, int]:
    """The ``[start, stop)`` rows of one of ``num_shards`` near-equal contiguous shards.

    Raises:
        ValueError: If ``shard`` is not in ``range(num_shards)``.
    """
    if num_shards < 1 or not 0 <= shard < num_shards:
        raise ValueError(f"shard {shard} is outside range({num_shards})")
    per_shard, remainder = divmod(total, num_shards)
    start = shard * per_shard + min(shard, remainder)
    return start, start + per_shard + (1 if shard < remainder else 0)


def iter_text_chunks(path: Path, start: int, stop: int, size: int) -> Iterator[list[str]]:
    """The texts of rows ``[start, stop)`` of a processed file, ``size`` at a time."""
    texts = (post.text for post in islice(read_posts(path), start, stop))
    while chunk := list(islice(texts, size)):
        yield chunk


def shard_directory(model_dir: Path, shard: int, num_shards: int) -> Path:
    """Where a shard is written: ``merged/`` when there is only one shard."""
    return model_dir / (MERGED_DIR if num_shards == 1 else f"shard_{shard}")


def _variant_name(scorer: StanceScorer) -> str:
    for name, variant in VARIANTS.items():
        if variant.prompt == scorer.prompt:
            return name
    return "custom"


def _summary(
    scorer: StanceScorer,
    *,
    topic_key: str,
    model_slug: str,
    source: Path,
    total: int,
    rows: tuple[int, int],
    arrays: _ScoreArrays,
) -> ScoreSummary:
    prompt = scorer.prompt
    return ScoreSummary(
        topic=topic_key,
        poles={"-1": scorer.topic.negative, "+1": scorer.topic.positive},
        model=scorer.model_name,
        model_slug=model_slug,
        source=str(source),
        total_rows=total,
        rows=rows,
        scale=(prompt.min_rating, prompt.max_rating),
        prompt_variant=_variant_name(scorer),
        prompt_style=prompt.style,
        include_rules=prompt.include_rules,
        include_examples=prompt.include_examples,
        max_chars=prompt.max_chars,
        backend="vllm",
        mean_score=float(np.mean(arrays.score)),
        std_score=float(np.std(arrays.score)),
        mean_confidence=float(np.mean(arrays.confidence)),
        created_utc=datetime.now(UTC).isoformat(),
    )


def score_shard(
    posts_path: Path,
    model_dir: Path,
    scorer: StanceScorer,
    *,
    topic_key: str,
    model_slug: str,
    shard: int = 0,
    num_shards: int = 1,
    total: int | None = None,
    chunk_size: int = 2048,
    resume: bool = True,
) -> Path:
    """Score one shard of a processed posts file, resuming an interrupted run.

    Args:
        posts_path: The processed posts file.
        model_dir: ``scores/<stem>/<topic>/<model>/``.
        scorer: The scorer to apply.
        topic_key: The topic's key, recorded in the summary.
        model_slug: The model's key, recorded in the summary.
        shard: This shard's index.
        num_shards: How many shards the file is split into.
        total: Rows in the file, or fewer to score only a prefix; counted when omitted.
        chunk_size: Rows scored and checkpointed per step.
        resume: Continue a started shard instead of starting over.

    Returns:
        The shard's directory.

    Raises:
        ValueError: If the file is empty or the saved progress is for other rows.
    """
    total = count_posts(posts_path) if total is None else total
    if total == 0:
        raise ValueError(f"no posts in {posts_path}")
    start, stop = shard_bounds(total, shard, num_shards)
    directory = shard_directory(model_dir, shard, num_shards)
    previous = ShardProgress.read(directory) if resume else None
    if previous is not None and (previous.start, previous.stop) != (start, stop):
        raise ValueError(
            f"{directory} holds rows [{previous.start}, {previous.stop}), not [{start}, {stop})"
        )
    progress = previous or ShardProgress(start, stop, 0)
    arrays = _ScoreArrays.open(
        directory, progress.size, len(scorer.prompt.ratings), create=previous is None
    )
    logger.info(
        "Scoring rows [%d, %d) of %s from row %d", start, stop, posts_path, start + progress.done
    )
    began, scored_now = time.monotonic(), 0
    chunks = iter_text_chunks(posts_path, start + progress.done, stop, chunk_size)
    for index, texts in enumerate(chunks, start=1):
        scores = scorer.score(texts)
        arrays.put(progress.done, scores)
        arrays.flush()
        progress = replace(progress, done=progress.done + len(scores))
        progress.write(directory)
        scored_now += len(scores)
        if index % _LOG_EVERY_CHUNKS == 0:
            rate = scored_now / max(time.monotonic() - began, 1e-9)
            logger.info(
                "Shard %d: %d/%d rows (%.1f posts/s)", shard, progress.done, progress.size, rate
            )
    summary = _summary(
        scorer,
        topic_key=topic_key,
        model_slug=model_slug,
        source=posts_path,
        total=total,
        rows=(start, stop),
        arrays=arrays,
    )
    summary.write(directory)
    logger.info("Shard %d done: %s (mean %.3f)", shard, directory, summary.mean_score)
    return directory


def merge_shards(model_dir: Path, num_shards: int) -> ScoreStore:
    """Concatenate finished shards into ``merged/``.

    Raises:
        ValueError: If a shard is missing or unfinished, or the shards leave gaps.
    """
    shards: list[tuple[ShardProgress, Path]] = []
    for index in range(num_shards):
        directory = model_dir / f"shard_{index}"
        progress = ShardProgress.read(directory)
        if progress is None or not progress.complete:
            raise ValueError(f"shard {directory} is missing or unfinished")
        shards.append((progress, directory))
    shards.sort(key=lambda item: item[0].start)
    expected = 0
    for progress, directory in shards:
        if progress.start != expected:
            raise ValueError(f"{directory} starts at row {progress.start}, expected {expected}")
        expected = progress.stop
    out = model_dir / MERGED_DIR
    first = ScoreStore.load(shards[0][1])
    arrays = _ScoreArrays.open(out, expected, first.distribution.shape[1], create=True)
    for progress, directory in shards:
        store = ScoreStore.load(directory)
        rows = slice(progress.start, progress.stop)
        arrays.score[rows] = store.score
        arrays.rating[rows] = store.rating
        arrays.confidence[rows] = store.confidence
        arrays.distribution[rows] = store.distribution
    arrays.flush()
    summary = replace(
        ScoreSummary.read(shards[0][1]),
        rows=(0, expected),
        mean_score=float(np.mean(arrays.score)),
        std_score=float(np.std(arrays.score)),
        mean_confidence=float(np.mean(arrays.confidence)),
        created_utc=datetime.now(UTC).isoformat(),
        shards=num_shards,
    )
    summary.write(out)
    ShardProgress(0, expected, expected).write(out)
    logger.info("Merged %d shards (%d rows) into %s", num_shards, expected, out)
    return ScoreStore.load(out)
