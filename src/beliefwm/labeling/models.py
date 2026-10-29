"""The language models that score posts.

Every stored score store was produced by one of these four; the keys double as
the store folder names (``scores/<stem>/<topic>/<key>/``).

Running on this host: GPU peer-to-peer is advertised but broken, so a model
sharded over two cards needs both ``NCCL_P2P_DISABLE=1`` in the environment and
vLLM's ``disable_custom_all_reduce``; with only one of them the engine hangs at
startup whatever the model size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One scoring model.

    Attributes:
        hub_id: Hugging Face model id.
        origin: Lab and country, so a comparison between models reads as one.
        parameters_b: Parameter count in billions.
        min_gpus: 24 GB cards needed at bfloat16 (above ~11B it takes two).
    """

    hub_id: str
    origin: str
    parameters_b: float
    min_gpus: int = 1


MODELS: Final[dict[str, ModelSpec]] = {
    "qwen3-8b": ModelSpec("Qwen/Qwen3-8B", "Alibaba, CN", 8.2),
    "llama3.1-8b": ModelSpec("meta-llama/Llama-3.1-8B-Instruct", "Meta, US", 8.0),
    "glm4-9b": ModelSpec("zai-org/GLM-4-9B-0414", "Zhipu AI, CN", 9.4),
    "qwen3-14b": ModelSpec("Qwen/Qwen3-14B", "Alibaba, CN", 14.8, min_gpus=2),
}
DEFAULT_MODEL: Final = "qwen3-8b"


def get_model(key: str) -> ModelSpec:
    """The model stored under ``key`` (e.g. ``"qwen3-8b"``).

    Raises:
        KeyError: If there is no such model.
    """
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {sorted(MODELS)}") from None
