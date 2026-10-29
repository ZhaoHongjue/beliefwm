"""Every rule that decides what a post's text becomes and which posts survive.

A source reader (:mod:`.incas`, :mod:`.twitter`, :mod:`.reddit`) only pulls a
:class:`RawPost` -- time, author, text -- out of its platform's record format.
Everything after that lives here, so a change to the cleaning is a change to this
file alone:

* :class:`StandardCleaning` -- normalise the text (URLs, HTML entities, retweet
  prefix, whitespace) and drop posts under five words. Used for the INCAS and
  COLING Twitter datasets.
* :class:`RedditCleaning` -- keep the comment as written, only stripped and capped
  at 2000 characters, and drop deleted/removed placeholders, bot authors and
  bodies under three characters. Used for the Arctic Shift Reddit datasets; it is
  what those datasets were originally built with.
* :func:`write_posts` -- optionally keep only active authors (at least
  ``min_user_posts`` surviving posts), then write the processed file.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Protocol

from beliefwm.data.jsonl import write_jsonl
from beliefwm.data.load.posts import Post, read_posts

logger = logging.getLogger(__name__)

# Leading "RT @user:" retweet marker (Twitter).
_RT_RE: Final = re.compile(r"^\s*RT\s+@\w+:\s*", re.IGNORECASE)
# URLs: http(s), bare www., and the platform-specific t.co / pic.twitter.com forms.
_URL_RE: Final = re.compile(
    r"(?:https?://|www\.)\S+|(?:pic\.twitter\.com|t\.co)/\S+", re.IGNORECASE
)
_MENTION_RE: Final = re.compile(r"@\w+")
_HASHTAG_RE: Final = re.compile(r"#\w+")
_WS_RE: Final = re.compile(r"\s+")

REDDIT_SKIP_AUTHORS: Final = frozenset({"", "[deleted]", "AutoModerator"})
REDDIT_SKIP_TEXTS: Final = frozenset({"[deleted]", "[removed]"})


@dataclass(frozen=True, slots=True)
class RawPost:
    """A post as read from its source, before any cleaning.

    Attributes:
        moment: Publication time, timezone-aware UTC.
        userid: Author id (may still be a placeholder such as ``[deleted]``).
        text: Text exactly as the source holds it.
    """

    moment: datetime
    userid: str
    text: str


class CleaningRule(Protocol):
    """Turns a raw post into a cleaned post, or rejects it."""

    def clean(self, raw: RawPost) -> Post | None:
        """The cleaned post, or ``None`` to drop it."""
        ...


@dataclass(frozen=True, slots=True)
class TextNormalizer:
    """Normalises one post's text.

    Unescapes HTML entities, applies NFKC unicode normalisation, removes URLs and
    collapses whitespace; optionally also strips the retweet prefix, mentions and
    hashtags.

    Attributes:
        strip_retweet_prefix: Drop a leading ``RT @user:`` marker.
        remove_mentions: Remove ``@user`` tokens.
        remove_hashtags: Remove ``#tag`` tokens.
    """

    strip_retweet_prefix: bool = True
    remove_mentions: bool = False
    remove_hashtags: bool = False

    def normalize(self, text: str) -> str:
        """The normalised text (empty when ``text`` is empty)."""
        if not text:
            return ""
        cleaned = unicodedata.normalize("NFKC", html.unescape(text))
        if self.strip_retweet_prefix:
            cleaned = _RT_RE.sub("", cleaned)
        cleaned = _URL_RE.sub(" ", cleaned)
        if self.remove_mentions:
            cleaned = _MENTION_RE.sub(" ", cleaned)
        if self.remove_hashtags:
            cleaned = _HASHTAG_RE.sub(" ", cleaned)
        return _WS_RE.sub(" ", cleaned).strip()


@dataclass(frozen=True, slots=True)
class StandardCleaning:
    """Normalise the text, then drop posts that are too short.

    Attributes:
        normalizer: The text normaliser.
        min_words: Drop posts whose normalised text has fewer words.
        min_chars: Drop posts whose normalised text has fewer characters.
    """

    normalizer: TextNormalizer = TextNormalizer()
    min_words: int = 5
    min_chars: int = 0

    def clean(self, raw: RawPost) -> Post | None:
        """The normalised post, or ``None`` when its text is too short."""
        text = self.normalizer.normalize(raw.text)
        if len(text) < self.min_chars or len(text.split()) < self.min_words:
            return None
        return Post(time=raw.moment.isoformat(), userid=raw.userid, text=text)


@dataclass(frozen=True, slots=True)
class RedditCleaning:
    """Keep a Reddit comment as written; drop placeholders, bots and near-empty bodies.

    Attributes:
        min_chars: Drop bodies shorter than this after stripping.
        max_chars: Cut bodies to this many characters.
    """

    min_chars: int = 3
    max_chars: int = 2000

    def clean(self, raw: RawPost) -> Post | None:
        """The stripped, capped comment, or ``None`` when it must be dropped."""
        text = raw.text.strip()
        if raw.userid in REDDIT_SKIP_AUTHORS or text in REDDIT_SKIP_TEXTS:
            return None
        if len(text) < self.min_chars:
            return None
        return Post(time=raw.moment.isoformat(), userid=raw.userid, text=text[: self.max_chars])


def in_period(moment: datetime, since: datetime | None, until: datetime | None) -> bool:
    """Whether ``moment`` lies in ``[since, until)``; a missing bound is open."""
    return (since is None or moment >= since) and (until is None or moment < until)


def clean_posts(
    raw_posts: Iterable[RawPost],
    rule: CleaningRule,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> Iterator[Post]:
    """Yield the posts that fall in ``[since, until)`` and survive ``rule``, in input order."""
    for raw in raw_posts:
        if not in_period(raw.moment, since, until):
            continue
        post = rule.clean(raw)
        if post is not None:
            yield post


def write_posts(
    destination: Path, posts: Iterable[Post], *, min_user_posts: int | None = None
) -> int:
    """Write the processed file, optionally keeping only active authors.

    With ``min_user_posts`` set, the posts are first written to a temporary file
    while authors are counted, and only posts by authors with at least that many
    posts are copied into ``destination``. Row order is kept either way.

    Args:
        destination: The processed ``.jsonl`` file to write.
        posts: Cleaned posts in their final order.
        min_user_posts: Minimum posts per author; ``None`` keeps everyone.

    Returns:
        The number of posts written.
    """
    if min_user_posts is None:
        written = write_jsonl(destination, (post.to_dict() for post in posts))
        logger.info("Wrote %d posts to %s", written, destination)
        return written
    temp = destination.with_name(f".{destination.stem}.all.jsonl")
    counts: Counter[str] = Counter()

    def counted() -> Iterator[dict[str, object]]:
        for post in posts:
            counts[post.userid] += 1
            yield post.to_dict()

    try:
        write_jsonl(temp, counted())
        active = {user for user, count in counts.items() if count >= min_user_posts}
        logger.info("%d of %d authors have >= %d posts", len(active), len(counts), min_user_posts)
        kept = (post.to_dict() for post in read_posts(temp) if post.userid in active)
        written = write_jsonl(destination, kept)
    finally:
        temp.unlink(missing_ok=True)
    logger.info("Wrote %d posts to %s", written, destination)
    return written
