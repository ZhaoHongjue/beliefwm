"""Tests for :mod:`beliefwm.labeling.news_reaction` with a fake engine."""

from __future__ import annotations

import math

import pytest

from beliefwm.data.load.news import NewsChunk
from beliefwm.labeling.news_reaction import (
    ATTENTION_PROMPT,
    DIRECTION_PROMPT,
    MAX_ARTICLE_CHARS,
    Article,
    expected_rating,
    join_articles,
    mentions,
    question,
    rate_articles,
)
from tests.labeling.conftest import FakeEngine, FakeLogprob, FakeTokenizer

ARTICLE = Article("u", "2022-09-23T10:00:00+00:00", "Truss unveils the mini-budget.")


def _chunk(url: str, text: str, number: int) -> NewsChunk:
    return NewsChunk(
        time=f"2022-09-0{number}T00:00:00+00:00", userid="bbc", text=text, url=url, chunk=number
    )


def test_join_articles_in_first_seen_order() -> None:
    chunks = [_chunk("b", "B1 ", 1), _chunk("a", "A1", 2), _chunk("b", " B2", 3)]
    assert join_articles(chunks) == [
        Article("b", "2022-09-01T00:00:00+00:00", "B1 B2"),
        Article("a", "2022-09-02T00:00:00+00:00", "A1"),
    ]


def test_mentions_is_case_insensitive() -> None:
    assert mentions(ARTICLE, ["TRUSS"])
    assert not mentions(ARTICLE, ["sunak"])


def test_question_fills_and_truncates() -> None:
    long = Article("u", "2022-09-23T10:00:00+00:00", "x" * (MAX_ARTICLE_CHARS + 50))
    text = question(DIRECTION_PROMPT, long, subject="Liz Truss", audience="people")
    assert text.startswith("A news article published on 2022-09-23:")
    assert "x" * (MAX_ARTICLE_CHARS + 1) not in text
    assert "opinion that people hold of Liz Truss" in text


def test_expected_rating() -> None:
    assert expected_rating({"7": 0.0}, 1, 7) == pytest.approx(7.0)
    assert expected_rating({" 2": math.log(0.5), "4": math.log(0.5), "x": 0.0}, 1, 5) == 3.0
    assert math.isnan(expected_rating({"x": 0.0}, 1, 5))


def test_rate_articles_centres_direction() -> None:
    engine = FakeEngine(
        answers=[
            {6: FakeLogprob(0.0, "6")},  # direction question
            {2: FakeLogprob(0.0, "2")},  # attention question
        ]
    )
    (reaction,) = rate_articles(engine, FakeTokenizer(), [ARTICLE], subject="Liz Truss")
    assert (reaction.url, reaction.direction) == ("u", 2.0)
    assert len(engine.prompts) == 2
    assert "talk about this news" in str(engine.prompts[1])
    assert ATTENTION_PROMPT.startswith("A news article")
