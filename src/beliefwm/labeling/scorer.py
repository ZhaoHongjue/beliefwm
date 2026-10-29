"""Scoring posts with a language model served by vLLM.

:class:`VLLMScorer` renders each post's prompt (:mod:`.prompts`), runs one
forward pass per post with vLLM, and reads the score from the top-k
log-probabilities at the answer position (:mod:`.rating`). vLLM's automatic
prefix caching computes the shared instruction prefix (~850 tokens of rubric and
rules) once, so the long prompt costs little at scale.

vLLM is an optional dependency (``uv sync --extra vllm``); it is imported only
when an engine is started.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from beliefwm.labeling.prompts import DEFAULT_PROMPT, ChatTemplate, PromptConfig, build_prompt
from beliefwm.labeling.rating import (
    TokenCodec,
    TopicScore,
    leading_whitespace_tokens,
    rating_token_ids,
    score_from_logprobs,
)
from beliefwm.labeling.topics import Topic

if TYPE_CHECKING:
    from vllm.inputs import TokensPrompt

logger = logging.getLogger(__name__)


class Tokenizer(ChatTemplate, TokenCodec, Protocol):
    """What the scorer needs from a Hugging Face tokenizer."""


class StanceScorer(Protocol):
    """Anything that scores a batch of posts toward one topic."""

    @property
    def topic(self) -> Topic:
        """The topic being scored."""
        ...

    @property
    def prompt(self) -> PromptConfig:
        """How the model is asked."""
        ...

    @property
    def model_name(self) -> str:
        """The scoring model's id."""
        ...

    def score(self, texts: Sequence[str]) -> list[TopicScore]:
        """One score per text, in input order."""
        ...


class _Logprob(Protocol):
    @property
    def logprob(self) -> float: ...


class _Completion(Protocol):
    @property
    def token_ids(self) -> Sequence[int]: ...

    @property
    def logprobs(self) -> Sequence[Mapping[int, _Logprob]] | None: ...


class _RequestOutput(Protocol):
    @property
    def outputs(self) -> Sequence[_Completion]: ...


class GenerateEngine(Protocol):
    """The part of ``vllm.LLM`` the scorer uses."""

    def generate(
        self,
        prompts: Sequence[str] | Sequence[TokensPrompt],
        sampling_params: object,
        *,
        use_tqdm: bool,
    ) -> Sequence[_RequestOutput]:
        """Run the prompts and return one output each, in order."""
        ...


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """How the vLLM engine is started.

    Attributes:
        tensor_parallel_size: GPUs the model is sharded over.
        gpu_memory_utilization: Share of each card vLLM may reserve.
        max_model_len: Context length; the detailed prompt is ~900 tokens.
        dtype: Weight precision.
        logprobs: Top log-probabilities requested at the answer position.
        enforce_eager: Skip CUDA-graph capture; faster to start, slower to run.
        quantization: Weight quantization (e.g. ``"fp8"`` to fit a shared card).
        answer_lookahead: Tokens decoded once at start-up to find a whitespace run
            the chat template leaves before the answer (0 disables the check).
    """

    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 4096
    dtype: str = "bfloat16"
    logprobs: int = 20
    enforce_eager: bool = False
    quantization: str | None = None
    answer_lookahead: int = 3


def start_engine(model: str, config: EngineConfig) -> GenerateEngine:
    """Start a vLLM engine for ``model`` (a Hugging Face id)."""
    from vllm import LLM

    logger.info("Starting vLLM for %s on %d GPU(s)", model, config.tensor_parallel_size)
    engine = LLM(
        model=model,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        dtype=config.dtype,  # type: ignore[arg-type]  # vLLM types this as a Literal of names
        enable_prefix_caching=True,
        enforce_eager=config.enforce_eager,
        quantization=config.quantization,  # type: ignore[arg-type]  # vLLM types this as a Literal of names
        # vLLM's own all-reduce uses GPU peer-to-peer directly, which hangs on this
        # host; NCCL_P2P_DISABLE=1 alone is not enough (see beliefwm.labeling.models).
        disable_custom_all_reduce=config.tensor_parallel_size > 1,
        disable_log_stats=True,
    )
    # vLLM's overloaded generate() signature is wider than GenerateEngine's, which
    # mypy cannot match structurally; the calls the scorer makes are all valid.
    return cast(GenerateEngine, engine)


def load_tokenizer(model: str) -> Tokenizer:
    """The Hugging Face tokenizer of ``model``."""
    from transformers import AutoTokenizer

    # AutoTokenizer returns a concrete tokenizer class chosen at runtime; every one
    # of them provides the chat-template and encode/decode methods Tokenizer names.
    return cast(Tokenizer, AutoTokenizer.from_pretrained(model))


class VLLMScorer:
    """Scores posts toward a topic with a vLLM engine.

    Args:
        model: Hugging Face id of the scoring model.
        topic: The topic to score.
        prompt: How the model is asked.
        engine_config: How the engine is started.
        engine: An already started engine (e.g. a fake in tests).
        tokenizer: The model's tokenizer; loaded from the hub when omitted.
    """

    def __init__(
        self,
        model: str,
        topic: Topic,
        prompt: PromptConfig = DEFAULT_PROMPT,
        engine_config: EngineConfig | None = None,
        *,
        engine: GenerateEngine | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._model = model
        self._topic = topic
        self._prompt = prompt
        self._engine_config = engine_config or EngineConfig()
        self._tokenizer = tokenizer or load_tokenizer(model)
        self._token_ids = rating_token_ids(self._tokenizer, prompt.min_rating, prompt.max_rating)
        self._engine = engine or start_engine(model, self._engine_config)
        self._answer_prefix: list[int] | None = None
        self._scored = 0
        self._missing = 0

    @property
    def topic(self) -> Topic:
        """The topic being scored."""
        return self._topic

    @property
    def prompt(self) -> PromptConfig:
        """How the model is asked."""
        return self._prompt

    @property
    def model_name(self) -> str:
        """The scoring model's Hugging Face id."""
        return self._model

    @property
    def missing_digit_rate(self) -> float:
        """Share of scored posts where some rating token fell outside the top-k."""
        return self._missing / self._scored if self._scored else 0.0

    def build_prompt(self, text: str) -> str:
        """The chat prompt sent for ``text``."""
        return build_prompt(self._tokenizer, self._topic, self._prompt, text)

    def answer_prefix(self) -> list[int]:
        """Whitespace tokens the chat template leaves before the answer (often none).

        Found once by greedily decoding a few tokens after a probe prompt: the run
        belongs to the template, not to the post.
        """
        if self._answer_prefix is not None:
            return self._answer_prefix
        lookahead = self._engine_config.answer_lookahead
        if lookahead <= 0:
            self._answer_prefix = []
            return self._answer_prefix
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=lookahead, temperature=0.0)
        probe = self._engine.generate([self.build_prompt("a post")], params, use_tqdm=False)
        generated = list(probe[0].outputs[0].token_ids)
        self._answer_prefix = leading_whitespace_tokens(self._tokenizer, generated)
        if self._answer_prefix:
            logger.info(
                "%s emits %r before answering; reading the digit after it",
                self._model,
                self._tokenizer.decode(self._answer_prefix),
            )
        return self._answer_prefix

    def score(self, texts: Sequence[str]) -> list[TopicScore]:
        """Score every text (one forward pass each, no sampling), in input order.

        Raises:
            ValueError: If the engine returns no log-probabilities for a post.
        """
        if not texts:
            return []
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=1, temperature=0.0, logprobs=self._engine_config.logprobs, detokenize=False
        )
        prefix = self.answer_prefix()
        prompts = [self.build_prompt(text) for text in texts]
        if prefix:
            # Appended as token ids: appending whitespace to the prompt text would
            # re-tokenise the seam and could merge it into the previous token.
            token_prompts: list[TokensPrompt] = [
                {"prompt_token_ids": self._tokenizer.encode(p, add_special_tokens=False) + prefix}
                for p in prompts
            ]
            outputs = self._engine.generate(token_prompts, params, use_tqdm=False)
        else:
            outputs = self._engine.generate(prompts, params, use_tqdm=False)
        wanted = {token for ids in self._token_ids.values() for token in ids}
        low, high = self._prompt.min_rating, self._prompt.max_rating
        results: list[TopicScore] = []
        for output in outputs:
            positions = output.outputs[0].logprobs
            if not positions:
                raise ValueError(f"{self._model} returned no log-probabilities")
            logprobs = {token: entry.logprob for token, entry in positions[0].items()}
            self._scored += 1
            self._missing += not wanted <= logprobs.keys()
            results.append(score_from_logprobs(logprobs, self._token_ids, low, high))
        return results
