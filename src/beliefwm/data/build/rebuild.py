"""Rebuilding a dataset's files from its raw downloads, following its catalog recipe.

Each function writes to a ``destination`` the caller chooses, so a rebuild can be
compared against the files in ``datasets/`` before anything there is replaced.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from beliefwm.data.build.cleaning import RawPost, StandardCleaning, clean_posts, write_posts
from beliefwm.data.build.incas import iter_incas_posts
from beliefwm.data.build.news import gdelt_daily_reactions, select_coling_news
from beliefwm.data.build.reddit import build_reddit_posts
from beliefwm.data.build.twitter import iter_tweets
from beliefwm.data.catalog import DATASETS_ROOT, DatasetSpec, NewsFeed
from beliefwm.data.jsonl import read_raw_files, write_jsonl


def recipe_inputs(spec: DatasetSpec, root: Path = DATASETS_ROOT) -> list[Path]:
    """The raw files a dataset's posts recipe reads, in reading order.

    Raises:
        FileNotFoundError: If a pattern matches no file.
    """
    directory = spec.directory(root)
    paths: list[Path] = []
    for pattern in spec.posts.inputs:
        matches = sorted(path for path in directory.glob(pattern) if path.is_file())
        if not matches:
            raise FileNotFoundError(f"{spec.name}: no raw file matches {pattern!r} in {directory}")
        paths.extend(matches)
    return paths


def rebuild_posts(spec: DatasetSpec, destination: Path, root: Path = DATASETS_ROOT) -> int:
    """Rebuild a dataset's processed posts file into ``destination``.

    Returns:
        The number of posts written.
    """
    recipe, inputs = spec.posts, recipe_inputs(spec, root)
    if recipe.source == "arctic_shift_reddit":
        if recipe.since is None or recipe.until is None or recipe.sample_every is None:
            raise ValueError(f"{spec.name}: a Reddit recipe needs since, until and sample_every")
        posts = build_reddit_posts(
            inputs, since=recipe.since, until=recipe.until, sample_every=recipe.sample_every
        )
        return write_posts(destination, posts, min_user_posts=recipe.min_user_posts)
    raw: Iterator[RawPost] = (
        iter_incas_posts(inputs)
        if recipe.source == "incas"
        else iter_tweets(inputs, language=recipe.language)
    )
    cleaned = clean_posts(raw, StandardCleaning(), since=recipe.since, until=recipe.until)
    return write_posts(destination, cleaned, min_user_posts=recipe.min_user_posts)


def rebuild_news_chunks(spec: DatasetSpec, destination: Path, root: Path = DATASETS_ROOT) -> int:
    """Rebuild a dataset's COLING'25 news chunk file into ``destination``.

    Returns:
        The number of chunks written.

    Raises:
        ValueError: If the dataset has no COLING'25 news.
    """
    recipe = spec.news_chunks
    if recipe is None:
        raise ValueError(f"{spec.name} has no COLING'25 news")
    records = read_raw_files([root / recipe.input])
    chunks = select_coling_news(records, recipe.tags, recipe.since, recipe.until)
    return write_jsonl(destination, (chunk.to_dict() for chunk in chunks))


def rebuild_gdelt_feed(feed: NewsFeed, destination: Path, root: Path = DATASETS_ROOT) -> int:
    """Rebuild a GDELT reaction file into ``destination``.

    Returns:
        The number of days written.

    Raises:
        ValueError: If ``feed`` is not a GDELT feed.
        FileNotFoundError: If its timeline directory holds no downloads.
    """
    if feed.gdelt is None:
        raise ValueError(f"news feed {feed.name!r} is not built from GDELT")
    files = sorted((root / feed.gdelt.timeline_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no GDELT downloads in {root / feed.gdelt.timeline_dir}")
    reactions = gdelt_daily_reactions(files, feed.gdelt.measure)
    return write_jsonl(destination, (reaction.to_dict() for reaction in reactions))
