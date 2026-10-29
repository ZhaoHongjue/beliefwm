"""Tests for :mod:`beliefwm.labeling.rating`."""

from __future__ import annotations

import math

import pytest

from beliefwm.labeling.rating import (
    leading_whitespace_tokens,
    mapped_score,
    rating_token_ids,
    score_from_logprobs,
)
from tests.labeling.conftest import FakeTokenizer

DIGITS = {rating: (rating, 100 + rating) for rating in range(1, 6)}


@pytest.mark.parametrize(("rating", "expected"), [(1, -1.0), (3, 0.0), (5, 1.0), (4, 0.5)])
def test_mapped_score(rating: float, expected: float) -> None:
    assert mapped_score(rating, 1, 5) == expected


def test_mapped_score_needs_a_range() -> None:
    with pytest.raises(ValueError, match="must exceed"):
        mapped_score(1, 5, 5)


def test_rating_token_ids_collect_both_spellings(tokenizer: FakeTokenizer) -> None:
    assert rating_token_ids(tokenizer, 1, 5) == DIGITS


def test_rating_token_ids_skip_split_spellings() -> None:
    class SplitSpace(FakeTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return [9000, int(text[1])] if text.startswith(" ") else [int(text)]

    assert rating_token_ids(SplitSpace(), 1, 2) == {1: (1,), 2: (2,)}


@pytest.mark.parametrize(("low", "high"), [(0, 0), (5, 1), (1, 10)])
def test_rating_token_ids_need_digit_scale(tokenizer: FakeTokenizer, low: int, high: int) -> None:
    with pytest.raises(ValueError, match="digits"):
        rating_token_ids(tokenizer, low, high)


def test_leading_whitespace(tokenizer: FakeTokenizer) -> None:
    newline, space, letter = ord("\n") + 1000, ord(" ") + 1000, ord("a") + 1000
    assert leading_whitespace_tokens(tokenizer, [newline, space, letter, newline]) == [
        newline,
        space,
    ]
    assert leading_whitespace_tokens(tokenizer, [3]) == []


def test_all_mass_on_one_digit() -> None:
    score = score_from_logprobs({5: 0.0}, DIGITS, 1, 5)
    assert score.score == pytest.approx(1.0)
    assert score.rating == pytest.approx(5.0)
    assert score.confidence == pytest.approx(1.0)


def test_spellings_pool_and_distribution_renormalises() -> None:
    half = math.log(0.25)
    score = score_from_logprobs({1: half, 101: half, 105: math.log(0.5)}, DIGITS, 1, 5)
    assert score.distribution[0] == pytest.approx(0.5)
    assert score.distribution[4] == pytest.approx(0.5)
    assert score.score == pytest.approx(0.0)


def test_confidence_is_the_digit_share_of_the_returned_mass() -> None:
    score = score_from_logprobs({3: math.log(0.3), 9000: math.log(0.7)}, DIGITS, 1, 5)
    assert score.confidence == pytest.approx(0.3)
    assert score.score == pytest.approx(0.0, abs=1e-12)


def test_no_digit_returned_gives_a_neutral_score_with_no_confidence() -> None:
    score = score_from_logprobs({9000: 0.0}, DIGITS, 1, 5)
    assert score.confidence == pytest.approx(0.0, abs=1e-20)
    assert score.score == pytest.approx(0.0, abs=1e-6)


def test_empty_logprobs() -> None:
    with pytest.raises(ValueError, match="no log-probabilities"):
        score_from_logprobs({}, DIGITS, 1, 5)
