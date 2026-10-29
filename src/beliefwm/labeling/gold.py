"""Hand-labelled gold sets: drawing them, storing them, and judging scores against them.

Models agreeing with each other does not make them right: in the first scoring
run Qwen and Llama disagreed about the direction of the whole corpus, and only
posts read and rated by a person could say which was right. ``texasgun`` and
``ruwar`` each have 250 such posts (``scores/<stem>/<topic>/gold/gold.jsonl``,
see :meth:`beliefwm.data.catalog.DatasetSpec.gold_path`):

* **random** (200) -- a uniform draw; accuracy measured on it is an unbiased
  estimate for the corpus, so prompt choices are decided on this stratum only.
* **hard** (50) -- drawn from the rows the models disagree on most; oversampled,
  so it is for error analysis, never for an accuracy estimate.

**Which metric decides.** A model gives a continuous score, a person an integer
rating. Comparing them by sign needs a neutral threshold, and a threshold could
be tuned to flatter any prompt; so the headline metric is Spearman correlation
with the gold rating, which needs none. Sign accuracy and kappa are reported
beside it at one fixed deadband, the same for every prompt.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from beliefwm.data.jsonl import read_jsonl, write_jsonl
from beliefwm.data.load.posts import read_posts
from beliefwm.labeling.agreement import (
    FloatArray,
    cohens_kappa,
    pearson,
    spearman,
    trichotomize,
)
from beliefwm.labeling.rating import mapped_score

type Stratum = Literal["random", "hard"]
type Metric = Literal[
    "spearman",
    "pearson",
    "sign_accuracy",
    "polar_accuracy",
    "flip_rate",
    "kappa",
    "mae",
    "neutral_rate",
    "gold_neutral_rate",
]

# Half a rating step on the 1..5 scale in [-1, 1] units: a score inside it reads
# as "no side", matching gold rating 3.
DEFAULT_GOLD_DEADBAND: Final = 0.25
BOOTSTRAP_RESAMPLES: Final = 2000


@dataclass(frozen=True, slots=True)
class GoldItem:
    """One hand-labelled post.

    Attributes:
        row: Row of the post in the processed file, so the label joins the
            row-aligned embeddings and scores.
        text: The post, copied in so the file can be audited on its own.
        rating: The person's rating on the topic's 1..5 rubric; 0 while unlabelled.
        stratum: Which draw produced the item.
        note: The annotator's free-text note; never shown to a model.
    """

    row: int
    text: str
    rating: int
    stratum: Stratum = "random"
    note: str = ""

    @property
    def labelled(self) -> bool:
        """Whether a rating has been given."""
        return self.rating != 0

    def to_dict(self) -> dict[str, object]:
        """The JSON row for this item."""
        return {
            "row": self.row,
            "rating": self.rating,
            "stratum": self.stratum,
            "note": self.note,
            "text": self.text,
        }


def _stratum(value: object) -> Stratum:
    if value == "random" or value is None:
        return "random"
    if value == "hard":
        return "hard"
    raise ValueError(f"unknown stratum {value!r}")


def read_gold(path: Path, *, labelled_only: bool = True) -> list[GoldItem]:
    """Read a gold file in file order.

    Args:
        path: The gold JSONL.
        labelled_only: Drop items still rated 0.

    Raises:
        ValueError: If a row lacks a field or repeats a post row.
    """
    items: list[GoldItem] = []
    seen: set[int] = set()
    for record in read_jsonl(path):
        row, text, rating = record.get("row"), record.get("text"), record.get("rating")
        if not (isinstance(row, int) and isinstance(text, str) and isinstance(rating, int)):
            raise ValueError(f"{path} has a row that is not a gold item: {record}")
        if row in seen:
            raise ValueError(f"{path} repeats post row {row}")
        seen.add(row)
        note = record.get("note")
        item = GoldItem(
            row,
            text,
            rating,
            _stratum(record.get("stratum")),
            note if isinstance(note, str) else "",
        )
        if item.labelled or not labelled_only:
            items.append(item)
    return items


def write_gold(path: Path, items: Iterable[GoldItem]) -> int:
    """Write gold items, one per line. Returns how many were written."""
    return write_jsonl(path, (item.to_dict() for item in items))


def uniform_rows(total: int, count: int, seed: int) -> list[int]:
    """``count`` distinct rows drawn uniformly from ``range(total)``, sorted.

    Raises:
        ValueError: If more rows are asked for than exist.
    """
    if count > total:
        raise ValueError(f"cannot draw {count} distinct rows from {total}")
    rng = np.random.default_rng(seed)
    return sorted(int(row) for row in rng.choice(total, size=count, replace=False))


def disagreement(scores: Sequence[FloatArray]) -> NDArray[np.float64]:
    """Per-row spread of several models' scores (population standard deviation).

    Raises:
        ValueError: If fewer than two models are given.
    """
    if len(scores) < 2:
        raise ValueError("disagreement needs at least two models")
    stacked = np.stack([np.asarray(values, dtype=np.float64) for values in scores])
    return np.asarray(stacked.std(axis=0), dtype=np.float64)


def hard_rows(
    spread: FloatArray,
    count: int,
    seed: int,
    *,
    exclude: Iterable[int] = (),
    quantile: float = 0.9,
) -> list[int]:
    """``count`` rows drawn from the most-disagreed-upon tail of ``spread``, sorted.

    Drawing within the tail, instead of taking the ``count`` largest spreads,
    keeps the stratum hard but varied rather than a cluster of near-identical
    pathological posts.

    Raises:
        ValueError: If the tail holds fewer than ``count`` rows outside ``exclude``.
    """
    values = np.asarray(spread, dtype=np.float64)
    threshold = float(np.quantile(values, quantile))
    blocked = set(exclude)
    candidates = [
        int(row) for row in np.flatnonzero(values >= threshold) if int(row) not in blocked
    ]
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} rows above the {quantile:.0%} spread quantile")
    rng = np.random.default_rng(seed)
    return sorted(int(row) for row in rng.choice(candidates, size=count, replace=False))


def draw_candidates(
    posts_path: Path,
    total: int,
    *,
    random: int,
    seed: int,
    spread: FloatArray | None = None,
    hard: int = 0,
) -> list[GoldItem]:
    """Unlabelled gold candidates: a uniform draw plus, optionally, a hard draw.

    Args:
        posts_path: The processed posts file.
        total: Rows in the file.
        random: Size of the uniform draw.
        seed: Seed of the uniform draw; the hard draw uses ``seed + 1``.
        spread: Per-row model disagreement (:func:`disagreement`), needed for ``hard``.
        hard: Size of the hard draw, taken from rows not in the uniform draw.

    Returns:
        Items with rating 0 in row order, skipping posts with empty text.

    Raises:
        ValueError: If ``hard`` is asked for without ``spread``.
    """
    strata: dict[int, Stratum] = dict.fromkeys(uniform_rows(total, random, seed), "random")
    if hard:
        if spread is None:
            raise ValueError("a hard draw needs the models' disagreement")
        strata |= dict.fromkeys(hard_rows(spread, hard, seed + 1, exclude=strata), "hard")
    texts = {
        row: post.text
        for row, post in enumerate(islice(read_posts(posts_path), max(strata) + 1))
        if row in strata
    }
    return [
        GoldItem(row=row, text=texts[row], rating=0, stratum=stratum)
        for row, stratum in sorted(strata.items())
        if texts[row].strip()
    ]


@dataclass(frozen=True, slots=True)
class GoldEvaluation:
    """How well one set of scores matches the gold ratings.

    Attributes:
        count: Items compared.
        spearman: Rank correlation with the gold rating -- the headline metric.
        pearson: Correlation with the gold rating mapped to ``[-1, 1]``.
        sign_accuracy: Share of items in the gold sign class (at the deadband).
        polar_accuracy: Sign accuracy on the items gold says take a side.
        flip_rate: Share of side-taking items given the opposite side; the error
            that does not average out over a corpus.
        kappa: Chance-corrected sign agreement with gold.
        mae: Mean absolute error against the mapped gold rating.
        neutral_rate: Share of scores inside the deadband.
        gold_neutral_rate: Share of gold ratings at the midpoint.
    """

    count: int
    spearman: float
    pearson: float
    sign_accuracy: float
    polar_accuracy: float
    flip_rate: float
    kappa: float
    mae: float
    neutral_rate: float
    gold_neutral_rate: float

    def to_dict(self) -> dict[str, float | int]:
        """JSON-ready mapping, metrics rounded to 4 decimals."""
        return {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in asdict(self).items()
        }


def gold_scores(
    ratings: Sequence[int], min_rating: int = 1, max_rating: int = 5
) -> NDArray[np.float64]:
    """Gold ratings mapped onto the ``[-1, 1]`` scale the models score on."""
    return np.array([mapped_score(r, min_rating, max_rating) for r in ratings], dtype=np.float64)


def _mean(mask: NDArray[np.bool_]) -> float:
    return float(np.mean(mask)) if mask.size else float("nan")


def evaluate(
    ratings: Sequence[int],
    predicted: FloatArray,
    *,
    min_rating: int = 1,
    max_rating: int = 5,
    deadband: float = DEFAULT_GOLD_DEADBAND,
) -> GoldEvaluation:
    """Judge scores against gold ratings.

    Args:
        ratings: Gold ratings.
        predicted: Scores in ``[-1, 1]``, aligned with ``ratings``.
        min_rating: Lowest rubric rating.
        max_rating: Highest rubric rating.
        deadband: ``|score|`` at or below which a score reads as "no side".

    Raises:
        ValueError: If the two inputs differ in length.
    """
    values = np.asarray(predicted, dtype=np.float64)
    if values.size != len(ratings):
        raise ValueError(f"{len(ratings)} gold ratings against {values.size} scores")
    truth = gold_scores(ratings, min_rating, max_rating)
    gold_signs = trichotomize(truth, deadband=0.0)
    signs = trichotomize(values, deadband)
    polar = gold_signs != 0
    return GoldEvaluation(
        count=int(values.size),
        spearman=spearman(truth, values),
        pearson=pearson(truth, values),
        sign_accuracy=_mean(gold_signs == signs),
        polar_accuracy=_mean(gold_signs[polar] == signs[polar]),
        flip_rate=_mean(signs[polar] == -gold_signs[polar]),
        kappa=cohens_kappa(gold_signs, signs),
        mae=float(np.mean(np.abs(values - truth))) if values.size else float("nan"),
        neutral_rate=_mean(signs == 0),
        gold_neutral_rate=_mean(gold_signs == 0),
    )


def _metric(
    ratings: NDArray[np.int64], predicted: FloatArray, metric: Metric, deadband: float
) -> float:
    result = evaluate([int(r) for r in ratings], predicted, deadband=deadband)
    return float(getattr(result, metric))


def _interval(draws: NDArray[np.float64]) -> tuple[float, float]:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


def bootstrap_ci(
    ratings: Sequence[int],
    predicted: FloatArray,
    *,
    metric: Metric = "spearman",
    deadband: float = DEFAULT_GOLD_DEADBAND,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile-bootstrap interval of one metric, resampling the gold items.

    A few hundred labels leave real uncertainty; without an interval a prompt
    two posts' worth of noise ahead looks like a winner.
    """
    values = np.asarray(predicted, dtype=np.float64)
    if values.size < 2:
        return (float("nan"), float("nan"))
    gold = np.asarray(ratings, dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        picks = rng.integers(0, values.size, size=values.size)
        draws[index] = _metric(gold[picks], values[picks], metric, deadband)
    return _interval(draws)


def paired_bootstrap(
    ratings: Sequence[int],
    left: FloatArray,
    right: FloatArray,
    *,
    metric: Metric = "spearman",
    deadband: float = DEFAULT_GOLD_DEADBAND,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float, float]:
    """The ``left - right`` difference in a metric on the same items, with its 95% interval.

    Paired because both are scored on the same posts: most sampling noise is
    shared and cancels. An interval that excludes zero is a real difference.

    Raises:
        ValueError: If the two score arrays differ in length.
    """
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size != b.size:
        raise ValueError(f"score arrays differ in length: {a.size} vs {b.size}")
    gold = np.asarray(ratings, dtype=np.int64)
    observed = _metric(gold, a, metric, deadband) - _metric(gold, b, metric, deadband=deadband)
    if a.size < 2:
        return (observed, float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        picks = rng.integers(0, a.size, size=a.size)
        draws[index] = _metric(gold[picks], a[picks], metric, deadband) - _metric(
            gold[picks], b[picks], metric, deadband=deadband
        )
    return (observed, *_interval(draws))


def confusion(
    ratings: Sequence[int], predicted: FloatArray, *, deadband: float = DEFAULT_GOLD_DEADBAND
) -> NDArray[np.int64]:
    """3x3 gold-by-predicted sign counts; rows and columns ordered -1, 0, +1."""
    truth = trichotomize(gold_scores(ratings), deadband=0.0)
    guess = trichotomize(np.asarray(predicted, dtype=np.float64), deadband)
    classes = (-1, 0, 1)
    return np.array(
        [[np.count_nonzero((truth == g) & (guess == p)) for p in classes] for g in classes],
        dtype=np.int64,
    )


def worst_errors(
    items: Sequence[GoldItem], predicted: FloatArray, *, limit: int = 20
) -> list[tuple[GoldItem, float, float]]:
    """The items scored furthest from gold, worst first, as ``(item, score, score - gold)``."""
    values = np.asarray(predicted, dtype=np.float64)
    errors = values - gold_scores([item.rating for item in items])
    order = np.argsort(-np.abs(errors), kind="stable")[:limit]
    return [(items[int(i)], float(values[int(i)]), float(errors[int(i)])) for i in order]


def rating_histogram(
    items: Sequence[GoldItem], min_rating: int = 1, max_rating: int = 5
) -> Mapping[int, int]:
    """Gold items per rating, including ratings nobody used."""
    counts = Counter(item.rating for item in items)
    return {rating: counts[rating] for rating in range(min_rating, max_rating + 1)}
