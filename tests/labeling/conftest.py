"""Fakes standing in for a Hugging Face tokenizer and a vLLM engine.

The fake tokenizer spells digit ``d`` as token ``d`` and ``" d"`` as token
``100 + d``; every other character is its own token (its code point + 1000), so
token ids round-trip through :meth:`FakeTokenizer.decode`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest


class FakeTokenizer:
    """Renders chat messages as ``<role>content`` blocks and tokenises per character."""

    def __init__(self, *, thinking_switch: bool = True) -> None:
        self.thinking_switch = thinking_switch
        self.thinking_seen: list[bool] = []

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: bool,
    ) -> object:
        if "enable_thinking" in kwargs:
            if not self.thinking_switch:
                raise TypeError("this template has no thinking switch")
            self.thinking_seen.append(kwargs["enable_thinking"])
        body = "".join(f"<{m['role']}>{m['content']}" for m in conversation)
        return body + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if text.isdigit() and len(text) == 1:
            return [int(text)]
        if len(text) == 2 and text[0] == " " and text[1].isdigit():
            return [100 + int(text[1])]
        return [ord(char) + 1000 for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            str(t) if t < 10 else f" {t - 100}" if t < 1000 else chr(t - 1000) for t in token_ids
        )


@dataclass(frozen=True)
class FakeLogprob:
    logprob: float
    decoded_token: str | None = None


@dataclass(frozen=True)
class FakeCompletion:
    token_ids: Sequence[int]
    logprobs: Sequence[dict[int, FakeLogprob]] | None


@dataclass(frozen=True)
class FakeOutput:
    outputs: Sequence[FakeCompletion]


@dataclass
class FakeEngine:
    """Answers each prompt with ``answer(prompt)`` as the top-k log-probabilities.

    ``generated`` is what a greedy multi-token probe returns (the answer-prefix check).
    """

    answer: dict[int, FakeLogprob] | None = None
    generated: list[int] = field(default_factory=list)
    prompts: list[object] = field(default_factory=list)
    answers: list[dict[int, FakeLogprob]] = field(default_factory=list)

    def generate(
        self, prompts: Sequence[object], sampling_params: object, *, use_tqdm: bool
    ) -> list[FakeOutput]:
        max_tokens = getattr(sampling_params, "max_tokens", 1)
        if max_tokens and max_tokens > 1:  # the answer-prefix probe
            return [FakeOutput([FakeCompletion(self.generated, None)]) for _ in prompts]
        self.prompts.extend(prompts)
        outputs = []
        for index, _ in enumerate(prompts):
            answer = self.answers[index % len(self.answers)] if self.answers else self.answer
            outputs.append(FakeOutput([FakeCompletion([], [answer] if answer else [])]))
        return outputs


def logprobs(**by_token: float) -> dict[int, FakeLogprob]:
    """Top-k map from ``t<id>=logprob`` keywords, e.g. ``logprobs(t5=0.0)``."""
    return {int(key[1:]): FakeLogprob(value, key) for key, value in by_token.items()}


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()
