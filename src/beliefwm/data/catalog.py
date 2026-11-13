"""The datasets of this project: where each one lives and how it was built.

Look a dataset up with :func:`get_dataset` and ask its :class:`DatasetSpec` for
paths instead of writing them by hand. Every dataset sits in
``datasets/<name>/`` with the same layout::

    raw/         source downloads (often symlinks to shared storage)
    processed/   <stem>.jsonl -- cleaned posts, one per line; the row order is fixed
    embeddings/  <stem>/      -- sentence embeddings, row-aligned with the posts
    scores/      <stem>/<topic>/<model>/merged/ -- LLM stance scores, row-aligned
    news/        news chunks and reaction signals (datasets with news only)

Each spec also records its *recipe*: the inputs and settings its processed file
and news files were built with, so :mod:`beliefwm.data.build.rebuild` can
reproduce them.

Roles: ``texasgun`` is where the world model is developed and ``ruwar`` is where
the frozen configuration is confirmed. The UK datasets test news as the world
model's action: news helps where news coverage and posting volume move together
(``uk_liz_truss``, ``ukpolitics``, ``ukpolitics2019``) and is expected not to
help where they do not (``russophobia``, ``unitedkingdom``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from beliefwm.data.build.news import GdeltMeasure

DATASETS_ROOT: Final = Path(__file__).resolve().parents[3] / "datasets"

type Source = Literal["incas", "coling_twitter", "arctic_shift_reddit"]
type Role = Literal["development", "confirmation", "news_effect", "negative_control"]


def utc_date(text: str) -> datetime:
    """Midnight UTC of a ``YYYY-MM-DD`` date."""
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class PostsRecipe:
    """How a processed posts file was built from the raw downloads.

    Attributes:
        source: Which reader parses the raw records.
        inputs: Glob patterns relative to the dataset directory; each pattern's
            matches are read in sorted order, patterns in the order given.
        since: First moment kept (``None``: no lower bound).
        until: First moment no longer kept (``None``: no upper bound).
        min_user_posts: Keep only authors with at least this many posts.
        sample_every: Keep one comment in this many (Reddit only).
        language: Keep only tweets Twitter tagged with this language (COLING'25 only).
    """

    source: Source
    inputs: tuple[str, ...]
    since: datetime | None = None
    until: datetime | None = None
    min_user_posts: int | None = None
    sample_every: int | None = None
    language: str | None = None


@dataclass(frozen=True, slots=True)
class ColingNewsRecipe:
    """How a dataset's COLING'25 news chunk file was selected.

    Attributes:
        input: The COLING'25 chunk dump, relative to the datasets root.
        tags: ``belong`` tags that mark the dataset's articles.
        since: First publication moment kept.
        until: First publication moment no longer kept.
    """

    tags: tuple[str, ...]
    since: datetime
    until: datetime
    input: str = "coling25_news/raw/all_news_chunk.jsonl"


@dataclass(frozen=True, slots=True)
class GdeltRecipe:
    """How a GDELT reaction file was built.

    Attributes:
        timeline_dir: Directory of GDELT timeline JSON downloads, relative to the
            datasets root; files are read in sorted order.
        measure: Raw daily article ``count`` or ``share`` per 10,000 articles.
    """

    timeline_dir: str
    measure: GdeltMeasure


@dataclass(frozen=True, slots=True)
class NewsFeed:
    """A reaction-signal file a dataset can use as the world model's action.

    Attributes:
        name: Short name (``coling``, ``gdelt_share``, ``gdelt_count``).
        path: The ``*_reactions.jsonl`` file, relative to the datasets root.
        gdelt: The recipe for GDELT feeds; ``None`` for LLM-rated COLING news,
            which an LLM produced from the news chunks.
    """

    name: str
    path: str
    gdelt: GdeltRecipe | None = None


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """One dataset.

    Attributes:
        name: Folder name under ``datasets/``.
        description: What the posts are.
        platform: ``twitter`` or ``reddit``.
        topic: The stance topic its posts were scored on.
        role: What the dataset is used for (see the module docstring).
        stem: Base name of the processed file and of its embedding/score folders.
        posts: Recipe of the processed file.
        news_chunks: Recipe of ``news/<name>_news.jsonl``, if the dataset has one.
        news_feeds: Reaction signals usable as the action, preferred one first.
    """

    name: str
    description: str
    platform: Literal["twitter", "reddit"]
    topic: str
    role: Role
    stem: str
    posts: PostsRecipe
    news_chunks: ColingNewsRecipe | None = None
    news_feeds: tuple[NewsFeed, ...] = ()

    def directory(self, root: Path = DATASETS_ROOT) -> Path:
        """``datasets/<name>``."""
        return root / self.name

    def posts_path(self, root: Path = DATASETS_ROOT) -> Path:
        """The processed posts file."""
        return self.directory(root) / "processed" / f"{self.stem}.jsonl"

    def embeddings_dir(self, root: Path = DATASETS_ROOT) -> Path:
        """The embedding store of the processed posts."""
        return self.directory(root) / "embeddings" / self.stem

    def scores_dir(self, root: Path = DATASETS_ROOT) -> Path:
        """The folder holding one score store per model for the dataset's topic."""
        return self.directory(root) / "scores" / self.stem / self.topic

    def gold_path(self, root: Path = DATASETS_ROOT) -> Path:
        """The hand-labelled gold set (exists for ``texasgun`` and ``ruwar`` only)."""
        return self.scores_dir(root) / "gold" / "gold.jsonl"

    def news_chunks_path(self, root: Path = DATASETS_ROOT) -> Path:
        """The COLING'25 news chunk file (exists only when ``news_chunks`` is set)."""
        return self.directory(root) / "news" / f"{self.name}_news.jsonl"

    def news_feed(self, name: str) -> NewsFeed:
        """The news feed called ``name``.

        Raises:
            KeyError: If the dataset has no such feed.
        """
        for feed in self.news_feeds:
            if feed.name == name:
                return feed
        known = [feed.name for feed in self.news_feeds]
        raise KeyError(f"{self.name} has no news feed {name!r} (has {known})")


UK_2022_START: Final = utc_date("2022-06-01")
UK_2022_END: Final = utc_date("2022-11-14")

# COLING'25 UK news rated by an LLM, plus GDELT UK coverage of the same months.
# All three UK 2022 datasets share these files.
_UK_2022_FEEDS: Final = (
    NewsFeed("coling", "uk_liz_truss/news/uk_liz_truss_reactions.jsonl"),
    NewsFeed(
        "gdelt_share",
        "ukpolitics/news/gdelt_share_reactions.jsonl",
        GdeltRecipe("gdelt/raw/uk2022", "share"),
    ),
    NewsFeed(
        "gdelt_count",
        "ukpolitics/news/gdelt_reactions.jsonl",
        GdeltRecipe("gdelt/raw/uk2022", "count"),
    ),
)

DATASETS: Final[tuple[DatasetSpec, ...]] = (
    DatasetSpec(
        name="texasgun",
        description="Twitter (INCAS), 2022-05-24 to 2022-06-29: Uvalde shooting, gun control",
        platform="twitter",
        topic="gun_control",
        role="development",
        stem="texasgun_active_min5",
        posts=PostsRecipe("incas", ("raw/*.jsonl",), min_user_posts=5),
    ),
    DatasetSpec(
        name="ruwar",
        description=(
            "Twitter (INCAS), 2022-02 to 2023-04: the Russian invasion of Ukraine. Built "
            "without a date filter, so a few back-filled older posts remain (earliest 2009)"
        ),
        platform="twitter",
        topic="russia_ukraine",
        role="confirmation",
        stem="ruwar_active_min5",
        posts=PostsRecipe("incas", ("raw/*.jsonl",), min_user_posts=5),
    ),
    DatasetSpec(
        name="uk_liz_truss",
        description="Twitter (COLING'25), 2022-06-01 to 2022-11-13: Liz Truss, retweets removed",
        platform="twitter",
        topic="liz_truss",
        role="news_effect",
        stem="uk_liz_truss_active_min5",
        posts=PostsRecipe(
            "coling_twitter",
            ("raw/liz.20220601-20221113.noretweets.jsonl",),
            since=UK_2022_START,
            until=UK_2022_END,
            min_user_posts=5,
        ),
        news_chunks=ColingNewsRecipe(("liz",), UK_2022_START, UK_2022_END),
        news_feeds=_UK_2022_FEEDS,
    ),
    DatasetSpec(
        name="ukpolitics",
        description="Reddit r/ukpolitics comments, 2022-06-01 to 2022-11-13, a 1-in-3 sample",
        platform="reddit",
        topic="liz_truss",
        role="news_effect",
        stem="ukpolitics_sample33",
        posts=PostsRecipe(
            "arctic_shift_reddit",
            ("raw/ukpolitics_comments_2022H2*.jsonl",),
            since=UK_2022_START,
            until=UK_2022_END,
            sample_every=3,
        ),
        news_feeds=_UK_2022_FEEDS,
    ),
    DatasetSpec(
        name="ukpolitics2019",
        description="Reddit r/ukpolitics comments, all of 2019 (Brexit), a 1-in-10 sample",
        platform="reddit",
        topic="brexit_2019",
        role="news_effect",
        stem="ukpolitics2019_sample",
        posts=PostsRecipe(
            "arctic_shift_reddit",
            ("raw/c_*.jsonl",),
            since=utc_date("2019-01-01"),
            until=utc_date("2020-01-01"),
            sample_every=10,
        ),
        news_feeds=(
            NewsFeed(
                "gdelt_share",
                "ukpolitics2019/news/gdelt_share_reactions.jsonl",
                GdeltRecipe("gdelt/raw/uk2019", "share"),
            ),
            NewsFeed(
                "gdelt_count",
                "ukpolitics2019/news/gdelt_reactions.jsonl",
                GdeltRecipe("gdelt/raw/uk2019", "count"),
            ),
        ),
    ),
    DatasetSpec(
        name="russophobia",
        description="Twitter (COLING'25), 2022-01-01 to 2022-12-24: Russophobia, originals only",
        platform="twitter",
        topic="russia_ukraine",
        role="negative_control",
        stem="russophobia_active_min5",
        posts=PostsRecipe(
            "coling_twitter",
            ("raw/russophobia.20220101-20221224.jsonl",),
            since=utc_date("2022-01-01"),
            until=utc_date("2022-12-25"),
            min_user_posts=5,
        ),
        news_chunks=ColingNewsRecipe(
            ("russophobia",), utc_date("2022-01-01"), utc_date("2022-12-25")
        ),
        news_feeds=(NewsFeed("coling", "russophobia/news/russophobia_reactions.jsonl"),),
    ),
    DatasetSpec(
        name="unitedkingdom",
        description=(
            "Reddit r/unitedkingdom comments, 2022-06-01 to 2022-11-13, a 1-in-3 sample "
            "(a general board: about 14% of it is politics)"
        ),
        platform="reddit",
        topic="liz_truss",
        role="negative_control",
        stem="unitedkingdom_sample",
        posts=PostsRecipe(
            "arctic_shift_reddit",
            ("raw/c_*.jsonl",),
            since=UK_2022_START,
            until=UK_2022_END,
            sample_every=3,
        ),
        news_feeds=_UK_2022_FEEDS,
    ),
    DatasetSpec(
        name="israel_hamas",
        description=(
            "Twitter (COLING'25), 2023-10-06 to 2024-01-10: the Israel-Hamas war, English "
            "tweets of authors with at least three"
        ),
        platform="twitter",
        topic="israel_hamas",
        role="news_effect",
        stem="israel_hamas_en_min3",
        posts=PostsRecipe(
            "coling_twitter",
            ("raw/israel_hamas.20231006-20240110.jsonl",),
            since=utc_date("2023-10-06"),
            until=utc_date("2024-01-11"),
            min_user_posts=3,
            language="en",
        ),
        news_chunks=ColingNewsRecipe(
            ("israel_hamas",), utc_date("2023-10-06"), utc_date("2024-01-11")
        ),
        news_feeds=(NewsFeed("coling", "israel_hamas/news/israel_hamas_reactions.jsonl"),),
    ),
)


def get_dataset(name: str) -> DatasetSpec:
    """The dataset called ``name``.

    Raises:
        KeyError: If there is no such dataset.
    """
    for spec in DATASETS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown dataset {name!r}; known: {[spec.name for spec in DATASETS]}")
