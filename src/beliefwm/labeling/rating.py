"""Reading a stance score from the model's next-token probabilities, without sampling.

The model is asked for one digit. Instead of letting it *write* a digit (random,
and easily derailed), one forward pass gives the log-probabilities of the next
token, and:

1. each rating digit's probability is pooled over the tokens that spell it;
2. those probabilities are renormalised over the ratings;
3. the expected rating is taken under them and mapped linearly onto ``[-1, 1]``.

The result depends only on the probabilities, so it is reproducible. The share
of probability the model put on digits at all is reported as ``confidence``.

The engine (vLLM) returns only the top-k log-probabilities at the answer
position. A digit outside the top-k is treated as having log-probability
:data:`ABSENT_LOGPROB`, i.e. essentially none, and ``confidence`` is the digits'
share of the returned top-k mass.

Reproducibility caveat: the probabilities themselves move slightly with how posts
are batched on the GPU. Re-running Qwen3-8B at a different batch size moved
scores by 0.019 on average (max 0.22; Pearson 0.9945), so treat a score as
accurate to about +/-0.02.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

# Log-probability given to a token the engine did not return.
ABSENT_LOGPROB: Final = -60.0


class TokenCodec(Protocol):
    """The part of a Hugging Face tokenizer that maps text to token ids and back."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Token ids of ``text``."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        """Text of ``token_ids``."""
        ...


@dataclass(frozen=True, slots=True)
class TopicScore:
    """One post's score.

    Attributes:
        score: Signed stance in ``[-1, 1]`` (expected rating, mapped).
        rating: Expected rating on the digit scale.
        confidence: Probability the model put on digit tokens, in ``[0, 1]``.
        distribution: Probability of each rating, lowest rating first.
    """

    score: float
    rating: float
    confidence: float
    distribution: tuple[float, ...]


def mapped_score(rating: float, min_rating: int, max_rating: int) -> float:
    """Map a rating linearly onto ``[-1, 1]`` (min to -1, midpoint to 0, max to +1).

    Raises:
        ValueError: If ``max_rating`` does not exceed ``min_rating``.
    """
    if max_rating <= min_rating:
        raise ValueError(f"max_rating must exceed min_rating, got {min_rating}..{max_rating}")
    return 2.0 * (rating - min_rating) / (max_rating - min_rating) - 1.0


def rating_token_ids(
    tokenizer: TokenCodec, min_rating: int, max_rating: int
) -> dict[int, tuple[int, ...]]:
    """The token ids that spell each rating digit at the answer position.

    A digit may be one token with or without a leading space, so both spellings
    are collected. Only single-token spellings count: a tokenizer that splits
    ``" 5"`` into a space and ``"5"`` would otherwise credit the bare space to
    every rating and flatten the scores.

    Raises:
        ValueError: If a rating is not a single digit, or has no single-token spelling.
    """
    if not 0 <= min_rating < max_rating <= 9:
        raise ValueError(f"ratings must be digits with min < max, got {min_rating}..{max_rating}")
    token_ids: dict[int, tuple[int, ...]] = {}
    for rating in range(min_rating, max_rating + 1):
        ids: set[int] = set()
        for spelling in (str(rating), f" {rating}"):
            encoded = tokenizer.encode(spelling, add_special_tokens=False)
            if len(encoded) == 1:
                ids.add(int(encoded[0]))
        if not ids:
            raise ValueError(f"the tokenizer has no single token for rating {rating}")
        token_ids[rating] = tuple(sorted(ids))
    return token_ids


def leading_whitespace_tokens(tokenizer: TokenCodec, token_ids: Sequence[int]) -> list[int]:
    """The run of leading tokens that decode to whitespace only.

    Some chat templates stop before a newline the model always emits first, so
    the token right after the prompt is not the answer. GLM-4-9B puts probability
    1.000 on ``"\\n"`` there. The caller appends this run to every prompt so the
    digit is read where the model actually answers; for Qwen and Llama it is empty.
    """
    prefix: list[int] = []
    for token_id in token_ids:
        text = tokenizer.decode([int(token_id)])
        if text == "" or not text.isspace():
            break
        prefix.append(int(token_id))
    return prefix


def _logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(value - top) for value in values))


def score_from_logprobs(
    logprobs: Mapping[int, float],
    token_ids: Mapping[int, Sequence[int]],
    min_rating: int,
    max_rating: int,
) -> TopicScore:
    """Score one post from the top-k log-probabilities at its answer position.

    Args:
        logprobs: Token id -> log-probability, as returned by the engine.
        token_ids: Rating -> the token ids that spell it (:func:`rating_token_ids`).
        min_rating: Lowest rating digit.
        max_rating: Highest rating digit.

    Raises:
        ValueError: If ``logprobs`` is empty.
    """
    if not logprobs:
        raise ValueError("no log-probabilities returned")
    ratings = range(min_rating, max_rating + 1)
    returned = _logsumexp(list(logprobs.values()))
    per_rating = [
        _logsumexp([logprobs.get(token, ABSENT_LOGPROB) for token in token_ids[rating]]) - returned
        for rating in ratings
    ]
    confidence = min(sum(math.exp(value) for value in per_rating), 1.0)
    pooled = _logsumexp(per_rating)
    distribution = tuple(math.exp(value - pooled) for value in per_rating)
    expected = sum(p * rating for p, rating in zip(distribution, ratings, strict=True))
    return TopicScore(
        score=sum(
            p * mapped_score(rating, min_rating, max_rating)
            for p, rating in zip(distribution, ratings, strict=True)
        ),
        rating=expected,
        confidence=confidence,
        distribution=distribution,
    )
