"""Tests for :mod:`beliefwm.labeling.scorer` with a fake engine (no GPU)."""

from __future__ import annotations

import pytest

from beliefwm.labeling.prompts import DEFAULT_PROMPT
from beliefwm.labeling.scorer import EngineConfig, VLLMScorer
from beliefwm.labeling.topics import get_topic
from tests.labeling.conftest import FakeEngine, FakeTokenizer, logprobs

pytest.importorskip("vllm")

TOPIC = get_topic("gun_control")
NEWLINE = ord("\n") + 1000


def _scorer(engine: FakeEngine, tokenizer: FakeTokenizer, lookahead: int = 3) -> VLLMScorer:
    return VLLMScorer(
        "fake/model",
        TOPIC,
        engine_config=EngineConfig(answer_lookahead=lookahead),
        engine=engine,
        tokenizer=tokenizer,
    )


def test_scores_in_order_from_text_prompts(tokenizer: FakeTokenizer) -> None:
    engine = FakeEngine(answers=[logprobs(t5=0.0), logprobs(t1=0.0)])
    scorer = _scorer(engine, tokenizer)
    scores = scorer.score(["first", "second"])
    assert [round(s.score, 6) for s in scores] == [1.0, -1.0]
    assert engine.prompts == [scorer.build_prompt("first"), scorer.build_prompt("second")]
    assert scorer.missing_digit_rate == 1.0  # the " d" spellings are never returned
    assert (scorer.model_name, scorer.topic, scorer.prompt) == ("fake/model", TOPIC, DEFAULT_PROMPT)


def test_answer_prefix_is_appended_as_tokens(tokenizer: FakeTokenizer) -> None:
    engine = FakeEngine(answer=logprobs(t3=0.0), generated=[NEWLINE, 3])
    scorer = _scorer(engine, tokenizer)
    scorer.score(["post"])
    assert scorer.answer_prefix() == [NEWLINE]
    (prompt,) = engine.prompts
    assert isinstance(prompt, dict)
    expected = tokenizer.encode(scorer.build_prompt("post"), add_special_tokens=False)
    assert prompt["prompt_token_ids"] == [*expected, NEWLINE]


def test_lookahead_off_skips_the_probe(tokenizer: FakeTokenizer) -> None:
    engine = FakeEngine(answer=logprobs(t3=0.0), generated=[NEWLINE])
    assert _scorer(engine, tokenizer, lookahead=0).answer_prefix() == []


def test_empty_batch_and_missing_logprobs(tokenizer: FakeTokenizer) -> None:
    scorer = _scorer(FakeEngine(answer=None), tokenizer)
    assert scorer.score([]) == []
    with pytest.raises(ValueError, match="no log-probabilities"):
        scorer.score(["post"])
