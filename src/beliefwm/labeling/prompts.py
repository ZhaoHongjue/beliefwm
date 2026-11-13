"""Turning a topic and a post into the chat prompt the model answers with one digit.

Two prompt styles exist:

* ``detailed`` -- task, issue, the topic's per-rating rubric, optionally the
  decision rules and the worked examples, then the post.
* ``simple`` -- the original short prompt: three to five scale anchors and the post.

Six combinations (:data:`PROMPT_VARIANTS`) were compared against hand labels;
:data:`DEFAULT_VARIANT` is the winner and is what every stored score used. The
others are kept as the evidence for that choice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from beliefwm.labeling.topics import Topic

type PromptStyle = Literal["detailed", "simple"]

# The rules that repair the failure modes seen in the first scoring run: models
# scoring the topic a post *mentions* rather than the stance its author takes,
# and models refusing the whole range. {lo}/{hi}/{mid} are filled per scale.
DECISION_RULES: Final[tuple[str, ...]] = (
    (
        "Rate the author's own position, not a position they quote, report, mock or attack. "
        "When the author attacks or mocks someone, work out what that target believes first, "
        "then rate the author as holding the opposing view. Attacks run in both directions: "
        "attacking the people who want change means the author opposes it, and attacking the "
        "people who block change means the author wants it. An angry post does not belong at "
        "the {hi} end merely for being angry."
    ),
    (
        "Sarcasm, irony and rhetorical questions count as what the author means, not what the "
        "words literally say."
    ),
    (
        'A retweet (text beginning "RT @user:") is an endorsement. Rate its content as the '
        "author's own view."
    ),
    (
        "Many posts are cut off mid-sentence and end in an ellipsis. Rate only what is "
        "visible; do not guess at the missing text."
    ),
    (
        "Judge position, not intensity. Anger on its own is not a position; anger with a "
        "target usually is."
    ),
    (
        "If the post carries no position of its own -- only @mentions, only a bare link, only "
        "a hashtag -- answer {mid}."
    ),
    (
        "If the post takes no side, is purely factual, or is not about the issue at all, "
        "answer {mid}."
    ),
    (
        "Reserve {lo} and {hi} for clear, committed positions. Use {lo_mid} and {hi_mid} when "
        "the lean is real but mild, hedged, or carried only by word choice."
    ),
    ("Answer with exactly one digit from {lo} to {hi}. No words, no punctuation, no explanation."),
)

# Stand-in body used to split the rendered prompt at the point the post goes in.

DEFAULT_SYSTEM_PROMPT: Final = (
    "You are a meticulous political-science annotator. You rate how a social-media "
    "post positions itself toward a specific topic on a numeric scale, judging the "
    "author's own stance rather than the topic they mention."
)


class ChatTemplate(Protocol):
    """The part of a Hugging Face tokenizer that renders chat messages."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool = ...,
    ) -> object:
        """Render ``conversation`` with the model's chat template."""
        ...


@dataclass(frozen=True, slots=True)
class PromptConfig:
    """How the model is asked.

    Attributes:
        style: ``"detailed"`` or ``"simple"``.
        min_rating: Lowest rating digit (maps to -1).
        max_rating: Highest rating digit (maps to +1); an odd span keeps the
            midpoint exactly neutral.
        include_rules: Show the decision rules (detailed style only).
        include_examples: Show the topic's worked examples (detailed style only).
        max_chars: Cut each post to this many characters.
        system_prompt: The system message.
        enable_thinking: Passed to chat templates with a thinking mode; kept off so
            the first answer token is the digit.
    """

    style: PromptStyle = "detailed"
    min_rating: int = 1
    max_rating: int = 5
    include_rules: bool = True
    include_examples: bool = False
    max_chars: int = 2000
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    enable_thinking: bool = False

    @property
    def ratings(self) -> list[int]:
        """Every rating digit, lowest first."""
        return list(range(self.min_rating, self.max_rating + 1))


@dataclass(frozen=True, slots=True)
class PromptVariant:
    """One prompt configuration entered into the hand-label comparison.

    Attributes:
        name: Short slug, used in results and on disk.
        prompt: The prompt configuration.
        description: What this variant tests.
    """

    name: str
    prompt: PromptConfig
    description: str


# Together the variants separate the three things that changed between the first
# scoring run and the current prompt -- the scale, the rubric, and the
# rules/examples -- so the comparison says which change did the work.
PROMPT_VARIANTS: Final[tuple[PromptVariant, ...]] = (
    PromptVariant(
        "simple-1-9",
        PromptConfig("simple", 1, 9, include_examples=True),
        "The original prompt: three anchors, nine digits. Baseline.",
    ),
    PromptVariant(
        "simple-1-5",
        PromptConfig("simple", 1, 5, include_examples=True),
        "The original prompt narrowed to five digits: isolates the scale change.",
    ),
    PromptVariant(
        "rubric",
        PromptConfig("detailed", 1, 5, include_rules=False, include_examples=False),
        "Per-rating rubric only, with no rules and no examples.",
    ),
    PromptVariant(
        "rubric+rules",
        PromptConfig("detailed", 1, 5, include_rules=True, include_examples=False),
        "Rubric plus the decision rules: isolates the rules' contribution.",
    ),
    PromptVariant(
        "rubric+examples",
        PromptConfig("detailed", 1, 5, include_rules=False, include_examples=True),
        "Rubric plus few-shot examples: isolates the examples' contribution.",
    ),
    PromptVariant(
        "detailed",
        PromptConfig("detailed", 1, 5, include_rules=True, include_examples=True),
        "The full prompt: rubric, rules and examples together.",
    ),
)
VARIANTS: Final[dict[str, PromptVariant]] = {variant.name: variant for variant in PROMPT_VARIANTS}

# Chosen by running all six against 400 hand-labelled posts (200 per topic for
# gun_control and russia_ukraine, uniformly drawn) with four models. Pooled sign
# accuracy against the hand labels:
#
#     rubric+rules     0.677      <- default
#     rubric+examples  0.671
#     rubric           0.664
#     detailed         0.648
#     simple-1-5       0.573
#     simple-1-9       0.509      <- what the first scoring run used
#
# simple-1-9 scores below the 0.55 that always guessing the majority class gets,
# and inverts the sign of 22% of the posts that take a side. The worked examples
# do not pay for themselves: adding them to the rules (``detailed``) costs 3
# points of sign accuracy and 0.04 of rank correlation.
DEFAULT_VARIANT: Final = "rubric+rules"
DEFAULT_PROMPT: Final = VARIANTS[DEFAULT_VARIANT].prompt


def scale_anchors(min_rating: int, max_rating: int, topic: Topic) -> list[str]:
    """The simple prompt's bullet anchors for the rating scale.

    A wide scale (1..9) also gets "moderately" anchors so the model uses the whole
    range instead of collapsing onto the poles and the midpoint.
    """
    midpoint = (min_rating + max_rating) // 2
    lines = [
        f"- {min_rating} = strongly {topic.negative}",
        f"- {midpoint} = genuinely balanced, or purely factual with no lean",
        f"- {max_rating} = strongly {topic.positive}",
    ]
    low_mid = (min_rating + midpoint) // 2
    high_mid = (midpoint + max_rating) // 2
    if low_mid > min_rating and high_mid < max_rating:
        lines.insert(1, f"- {low_mid} = moderately {topic.negative}")
        lines.insert(3, f"- {high_mid} = moderately {topic.positive}")
    return lines


def _rules(low: int, high: int) -> str:
    mid = (low + high) // 2
    return "\n".join(
        f"{index}. {rule.format(lo=low, hi=high, mid=mid, lo_mid=low + 1, hi_mid=high - 1)}"
        for index, rule in enumerate(DECISION_RULES, start=1)
    )


def detailed_message(topic: Topic, config: PromptConfig, text: str) -> str:
    """The detailed style's user message.

    Raises:
        ValueError: If the topic's rubric does not have one line per rating.
    """
    low, high = config.min_rating, config.max_rating
    if len(topic.rubric) != high - low + 1:
        raise ValueError(
            f"topic {topic.name!r} has {len(topic.rubric)} rubric lines for the "
            f"{low}..{high} scale; expected {high - low + 1}"
        )
    scale = "\n".join(f"{low + offset} = {line}" for offset, line in enumerate(topic.rubric))
    blocks = [
        (
            "TASK\nYou are given one social-media post. Decide where its author stands on a "
            "single political issue and answer with one digit."
        ),
        (
            f"ISSUE\n{topic.name}\nThe scale runs from {low}, which means the author "
            f"{topic.negative}, to {high}, which means the author {topic.positive}."
        ),
        f"SCALE\n{scale}",
    ]
    if config.include_rules:
        blocks.append(f"HOW TO DECIDE\n{_rules(low, high)}")
        if topic.guidance:
            cases = "\n".join(f"- {line}" for line in topic.guidance)
            blocks.append(f"SPECIAL CASES OF THIS ISSUE\n{cases}")
    else:
        # The answer format is the last decision rule, so without the rules the
        # model still has to be told to answer with a digit.
        blocks.append(
            f"ANSWER FORMAT\nAnswer with exactly one digit from {low} to {high}. "
            "No words, no punctuation, no explanation."
        )
    if config.include_examples and topic.examples:
        examples = "\n\n".join(
            f'Post:\n"""{example.text}"""\nRating: {example.rating}' for example in topic.examples
        )
        blocks.append(f"EXAMPLES\n\n{examples}")
    blocks.append(f'NOW RATE THIS POST\n\nPost:\n"""{text[: config.max_chars]}"""\nRating:')
    return "\n\n".join(blocks)


def simple_message(topic: Topic, config: PromptConfig, text: str) -> str:
    """The simple style's user message."""
    low, high = config.min_rating, config.max_rating
    anchors = "\n".join(scale_anchors(low, high, topic))
    return (
        f"Topic: {topic.name}\n\n"
        "This post was collected because it relates to the topic. Decide which "
        "side the author leans toward, even when the lean is subtle -- word "
        "choice, framing, and what is praised or blamed all count.\n\n"
        f"Rate the author's stance from {low} to {high}:\n"
        f"{anchors}\n"
        f"Use {(low + high) // 2} only when the post truly takes no side; otherwise pick "
        "the side it leans toward.\n\n"
        f"Reply with ONLY a single integer from {low} to {high}.\n\n"
        f'Post:\n"""{text[: config.max_chars]}"""\n\nRating:'
    )


def chat_messages(topic: Topic, config: PromptConfig, text: str) -> list[dict[str, str]]:
    """The system and user messages for one post."""
    user = (
        detailed_message(topic, config, text)
        if config.style == "detailed"
        else simple_message(topic, config, text)
    )
    return [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": user},
    ]


def render_chat(
    tokenizer: ChatTemplate, messages: Sequence[dict[str, str]], *, enable_thinking: bool
) -> str:
    """Apply the chat template, ending where the model's answer begins.

    Templates without a thinking switch (e.g. Llama) reject ``enable_thinking``;
    they are rendered without it.
    """
    try:
        rendered = tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
    if not isinstance(rendered, str):
        raise TypeError(f"chat template returned {type(rendered).__name__}, not text")
    return rendered


def build_prompt(tokenizer: ChatTemplate, topic: Topic, config: PromptConfig, text: str) -> str:
    """The full chat prompt for one post; the model's next token should be the digit."""
    messages = chat_messages(topic, config, text)
    return render_chat(tokenizer, messages, enable_thinking=config.enable_thinking)
