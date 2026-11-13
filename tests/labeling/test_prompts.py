"""Tests for :mod:`beliefwm.labeling.prompts`."""

from __future__ import annotations

from dataclasses import replace

import pytest

from beliefwm.labeling.prompts import (
    DEFAULT_PROMPT,
    DEFAULT_VARIANT,
    VARIANTS,
    PromptConfig,
    build_prompt,
    chat_messages,
    detailed_message,
    render_chat,
    scale_anchors,
    simple_message,
)
from beliefwm.labeling.topics import get_topic
from tests.labeling.conftest import FakeTokenizer

TOPIC = get_topic("liz_truss")


def test_default_prompt_is_the_chosen_variant() -> None:
    assert DEFAULT_VARIANT == "rubric+rules"
    assert PromptConfig() == DEFAULT_PROMPT
    assert len(VARIANTS) == 6


def test_detailed_message_sections_and_post() -> None:
    message = detailed_message(TOPIC, DEFAULT_PROMPT, "my post")
    for section in ("TASK", "ISSUE", "SCALE", "HOW TO DECIDE", "NOW RATE THIS POST"):
        assert section in message
    assert "EXAMPLES" not in message
    assert "9. Answer with exactly one digit from 1 to 5." in message
    assert message.endswith('Post:\n"""my post"""\nRating:')


def test_detailed_without_rules_still_asks_for_a_digit() -> None:
    message = detailed_message(TOPIC, VARIANTS["rubric+examples"].prompt, "p")
    assert "HOW TO DECIDE" not in message
    assert "ANSWER FORMAT\nAnswer with exactly one digit from 1 to 5." in message
    assert "EXAMPLES" in message


def test_post_is_cut_to_max_chars() -> None:
    message = detailed_message(TOPIC, replace(DEFAULT_PROMPT, max_chars=3), "abcdef")
    assert '"""abc"""' in message


def test_rubric_must_match_the_scale() -> None:
    with pytest.raises(ValueError, match="rubric lines"):
        detailed_message(TOPIC, VARIANTS["simple-1-9"].prompt, "p")


@pytest.mark.parametrize(
    ("low", "high", "count"),
    [(1, 3, 3), (1, 5, 5), (1, 9, 5)],
)
def test_scale_anchors(low: int, high: int, count: int) -> None:
    anchors = scale_anchors(low, high, TOPIC)
    assert len(anchors) == count
    assert anchors[0].startswith(f"- {low} = strongly")


def test_simple_message_uses_anchors() -> None:
    message = simple_message(TOPIC, VARIANTS["simple-1-9"].prompt, "p")
    assert "- 3 = moderately" in message
    assert "Use 5 only when" in message


def test_chat_messages_and_rendering(tokenizer: FakeTokenizer) -> None:
    messages = chat_messages(TOPIC, DEFAULT_PROMPT, "p")
    assert [m["role"] for m in messages] == ["system", "user"]
    prompt = build_prompt(tokenizer, TOPIC, DEFAULT_PROMPT, "p")
    assert prompt.startswith("<system>") and prompt.endswith("<assistant>")
    assert tokenizer.thinking_seen == [False]


def test_render_without_thinking_switch() -> None:
    plain = FakeTokenizer(thinking_switch=False)
    assert render_chat(plain, [{"role": "user", "content": "x"}], enable_thinking=False) == (
        "<user>x<assistant>"
    )


def test_render_rejects_token_output() -> None:
    class TokenTemplate(FakeTokenizer):
        def apply_chat_template(
            self,
            conversation: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            **kwargs: bool,
        ) -> object:
            return [1, 2]

    with pytest.raises(TypeError, match="not text"):
        render_chat(TokenTemplate(), [], enable_thinking=False)


def test_topic_guidance_follows_the_general_rules() -> None:
    topic = get_topic("left_right_uk")
    message = detailed_message(topic, DEFAULT_PROMPT, "p")
    assert message.index("HOW TO DECIDE") < message.index("SPECIAL CASES OF THIS ISSUE")
    assert message.index("SPECIAL CASES OF THIS ISSUE") < message.index("NOW RATE THIS POST")
    assert all(f"- {line}" in message for line in topic.guidance)
    without_rules = detailed_message(topic, VARIANTS["rubric"].prompt, "p")
    assert "SPECIAL CASES" not in without_rules
    assert "SPECIAL CASES" not in detailed_message(TOPIC, DEFAULT_PROMPT, "p")
