"""Saving a trained BeliefWMv1 to one file and loading it back.

The file holds the model's configuration and parameters. Only plain values and
tensors are stored, so it loads with ``torch.load(weights_only=True)`` and no
code from the file is ever run.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Final

import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.model.config import BeliefWMv1Config, LossWeights
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig

FORMAT: Final = "BeliefWMv1/1"


def save_model(model: BeliefWMv1, path: Path) -> None:
    """Write the model's configuration and parameters to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": FORMAT, "config": asdict(model.config), "state": model.state_dict()}
    torch.save(payload, path)


def load_model(path: Path, device: torch.device | str = "cpu") -> BeliefWMv1:
    """Read a model written by :func:`save_model`, in eval mode.

    Raises:
        ValueError: If the file is not a saved BeliefWMv1.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not a saved {FORMAT} model")
    raw = payload["config"]
    config = BeliefWMv1Config(
        encoder=EncoderConfig(**raw["encoder"]),
        predictor=PredictorConfig(**raw["predictor"]),
        target=TargetConfig(**raw["target"]),
        prediction_slices=int(raw["prediction_slices"]),
        weights=LossWeights(**raw["weights"]),
    )
    model = BeliefWMv1(config).to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model
