"""Training settings. The defaults are the texasgun recipe."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """How a model is trained.

    Attributes:
        epochs: Passes over the training transitions.
        batch_size: Window pairs per optimiser step.
        lr: Peak learning rate of AdamW.
        weight_decay: AdamW weight decay.
        min_lr_fraction: The cosine schedule ends at this fraction of ``lr``.
        grad_clip: Largest gradient norm per step.
        stride_mix: Strides drawn uniformly, one per batch. A stride of ``k``
            pairs each source window with the window ``k`` steps later and pushes
            the crowd ``k`` times before comparing. texasgun's recipe trains at
            stride 8 three batches in four, which made long free-running
            forecasts better without hurting one-step ones.
        seed: Seed of every random stream.
        device: Torch device (``"cpu"``, ``"cuda:1"``, ...).
    """

    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    min_lr_fraction: float = 0.1
    grad_clip: float = 1.0
    stride_mix: tuple[int, ...] = (8, 8, 8, 1)
    seed: int = 0
    device: str = "cpu"
