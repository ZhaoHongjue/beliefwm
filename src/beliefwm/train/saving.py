"""Saving a trained BeliefWMv1 or BeliefWMv2 to one file and loading it back.

The file holds the model's configuration and parameters. Only plain values and
tensors are stored, so it loads with ``torch.load(weights_only=True)`` and no
code from the file is ever run.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.config import BeliefWMv1Config, BeliefWMv2Config, LossWeights
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig

FORMAT: Final = "BeliefWMv1/1"
FORMAT_V2: Final = "BeliefWMv2/1"


def save_model(model: BeliefWMv1, path: Path) -> None:
    """Write the model's configuration and parameters to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, BeliefWMv2):
        payload = {"format": FORMAT_V2, "config": asdict(model.settings)}
    else:
        payload = {"format": FORMAT, "config": asdict(model.config)}
    torch.save({**payload, "state": model.state_dict()}, path)


def _v1_config(raw: dict[str, Any]) -> BeliefWMv1Config:
    return BeliefWMv1Config(
        encoder=EncoderConfig(**raw["encoder"]),
        predictor=PredictorConfig(**raw["predictor"]),
        target=TargetConfig(**raw["target"]),
        prediction_slices=int(raw["prediction_slices"]),
        weights=LossWeights(**raw["weights"]),
    )


def load_model(path: Path, device: torch.device | str = "cpu") -> BeliefWMv1:
    """Read a model written by :func:`save_model`, in eval mode.

    Raises:
        ValueError: If the file is not a saved BeliefWMv1 or BeliefWMv2.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    kind = payload.get("format") if isinstance(payload, dict) else None
    if kind == FORMAT:
        model = BeliefWMv1(_v1_config(payload["config"]))
    elif kind == FORMAT_V2:
        raw = payload["config"]
        model = BeliefWMv2(
            BeliefWMv2Config(
                base=_v1_config(raw["base"]),
                mass_weight=float(raw["mass_weight"]),
                action_dim=int(raw["action_dim"]),
            )
        )
    else:
        raise ValueError(f"{path} is not a saved {FORMAT} or {FORMAT_V2} model")
    model = model.to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model
