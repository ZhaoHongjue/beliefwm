"""An LLM's prior on how the public reacts to a news article.

The world model takes news as an *action* on the crowd. An article's own stance
carries no signal about the crowd's next move, but the public reaction to the
event it reports does, and an instruction-tuned LLM holds a prior on that. Each
article is reduced to two numbers read from next-token probabilities, as with
post scores:

* ``direction`` in ``[-3, 3]`` -- how the article shifts the public's opinion of
  the subject (a 1..7 rating centred on 4, "no change");
* ``attention`` in ``[1, 5]`` -- how much the public would talk about it.

The world model then calibrates this prior against the measured crowd instead of
trusting it outright. Only articles that mention the subject are rated.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from beliefwm.data.load.news import NewsChunk, NewsReaction
from beliefwm.labeling.prompts import ChatTemplate, render_chat

logger = logging.getLogger(__name__)

DIRECTION_RANGE: Final = (1, 7)
ATTENTION_RANGE: Final = (1, 5)
NEUTRAL_DIRECTION: Final = 4.0
MAX_ARTICLE_CHARS: Final = 1200
DEFAULT_AUDIENCE: Final = "people posting on Twitter in the UK"

DIRECTION_PROMPT: Final = (
    'A news article published on {date}:\n"{text}"\n\n'
    "Considering only this news, how would it shift the opinion that {audience} hold of "
    "{subject}, on the day it appears? Answer with one digit: 1 = much more negative, "
    "2 = more negative, 3 = slightly more negative, 4 = no change, 5 = slightly more "
    "positive, 6 = more positive, 7 = much more positive."
)
ATTENTION_PROMPT: Final = (
    'A news article published on {date}:\n"{text}"\n\n'
    "How much would {audience} talk about this news, on the day it appears? Answer with "
    "one digit: 1 = not at all, 2 = a little, 3 = moderately, 4 = a lot, 5 = it dominates "
    "the conversation."
)


@dataclass(frozen=True, slots=True)
class Article:
    """One news article with its chunks joined.

    Attributes:
        url: Article URL.
        time: Publication time, ISO 8601.
        text: Article text, title first.
    """

    url: str
    time: str
    text: str


def join_articles(chunks: Iterable[NewsChunk]) -> list[Article]:
    """Group news chunks into articles, in order of first appearance."""
    times: dict[str, str] = {}
    texts: dict[str, list[str]] = {}
    for chunk in chunks:
        if chunk.url not in texts:
            times[chunk.url], texts[chunk.url] = chunk.time, []
        texts[chunk.url].append(chunk.text.strip())
    return [Article(url, times[url], " ".join(parts)) for url, parts in texts.items()]


def mentions(article: Article, keywords: Iterable[str]) -> bool:
    """Whether the article mentions any keyword (case-insensitive)."""
    lowered = article.text.lower()
    return any(keyword.lower() in lowered for keyword in keywords)


def question(template: str, article: Article, *, subject: str, audience: str) -> str:
    """One question about one article; the article is cut to :data:`MAX_ARTICLE_CHARS`."""
    return template.format(
        date=article.time[:10],
        text=article.text[:MAX_ARTICLE_CHARS],
        subject=subject,
        audience=audience,
    )


def expected_rating(top_logprobs: Mapping[str, float], low: int, high: int) -> float:
    """Expected rating under the digit tokens' renormalised probabilities.

    Args:
        top_logprobs: Decoded token -> log-probability at the answer position.
        low: Lowest rating digit.
        high: Highest rating digit.

    Returns:
        The expectation, or ``nan`` when no rating digit is among the tokens.
    """
    allowed = {str(value): value for value in range(low, high + 1)}
    mass: dict[int, float] = {}
    for token, logprob in top_logprobs.items():
        rating = allowed.get(token.strip())
        if rating is not None:
            mass[rating] = mass.get(rating, 0.0) + math.exp(logprob)
    total = sum(mass.values())
    if total <= 0.0:
        return math.nan
    return sum(rating * weight for rating, weight in mass.items()) / total


class _DecodedLogprob(Protocol):
    @property
    def logprob(self) -> float: ...

    @property
    def decoded_token(self) -> str | None: ...


class _Completion(Protocol):
    @property
    def logprobs(self) -> Sequence[Mapping[int, _DecodedLogprob]] | None: ...


class _RequestOutput(Protocol):
    @property
    def outputs(self) -> Sequence[_Completion]: ...


class ReactionEngine(Protocol):
    """The part of ``vllm.LLM`` the reaction rater uses."""

    def generate(
        self, prompts: Sequence[str], sampling_params: object, *, use_tqdm: bool
    ) -> Sequence[_RequestOutput]:
        """Run the prompts and return one output each, in order."""
        ...


def _ratings(engine: ReactionEngine, prompts: Sequence[str], low: int, high: int) -> list[float]:
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    ratings: list[float] = []
    for output in engine.generate(list(prompts), params, use_tqdm=False):
        positions = output.outputs[0].logprobs
        if not positions:
            ratings.append(math.nan)
            continue
        top = {str(entry.decoded_token): entry.logprob for entry in positions[0].values()}
        ratings.append(expected_rating(top, low, high))
    return ratings


def rate_articles(
    engine: ReactionEngine,
    tokenizer: ChatTemplate,
    articles: Sequence[Article],
    *,
    subject: str,
    audience: str = DEFAULT_AUDIENCE,
) -> list[NewsReaction]:
    """Ask the model both questions about every article.

    Args:
        engine: A started vLLM engine.
        tokenizer: The model's tokenizer, for its chat template.
        articles: The articles to rate.
        subject: Whose public opinion is asked about (e.g. ``"Liz Truss"``).
        audience: Whose reaction is asked about.

    Returns:
        One reaction per article, in order; ``direction`` is centred on "no change".
    """

    def ask(template: str) -> list[str]:
        return [
            render_chat(
                tokenizer,
                [
                    {
                        "role": "user",
                        "content": question(template, a, subject=subject, audience=audience),
                    }
                ],
                enable_thinking=False,
            )
            for a in articles
        ]

    logger.info("Rating %d articles about %s", len(articles), subject)
    directions = _ratings(engine, ask(DIRECTION_PROMPT), *DIRECTION_RANGE)
    attentions = _ratings(engine, ask(ATTENTION_PROMPT), *ATTENTION_RANGE)
    return [
        NewsReaction(article.url, article.time, direction - NEUTRAL_DIRECTION, attention)
        for article, direction, attention in zip(articles, directions, attentions, strict=True)
    ]
