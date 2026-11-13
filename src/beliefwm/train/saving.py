"""Saving a trained BeliefWMv1, BeliefWMv2, BeliefWMv3 or BeliefWMv4 to one file and back.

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
from beliefwm.model.belief_wm_v3 import BeliefWMv3
from beliefwm.model.belief_wm_v4 import BeliefWMv4
from beliefwm.model.config import (
    BeliefWMv1Config,
    BeliefWMv2Config,
    BeliefWMv3Config,
    BeliefWMv3Weights,
    BeliefWMv4Config,
    BeliefWMv4Weights,
    LossWeights,
)
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig
from beliefwm.module.prototypes import PrototypeConfig
from beliefwm.module.reweighting import ReweightingConfig
from beliefwm.train.trainer import WorldModel

FORMAT: Final = "BeliefWMv1/1"
FORMAT_V2: Final = "BeliefWMv2/1"
FORMAT_V3: Final = "BeliefWMv3/1"
FORMAT_V4: Final = "BeliefWMv4/1"


def save_model(model: WorldModel, path: Path) -> None:
    """Write the model's configuration and parameters to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, BeliefWMv4):
        payload = {"format": FORMAT_V4, "config": asdict(model.config)}
    elif isinstance(model, BeliefWMv3):
        payload = {"format": FORMAT_V3, "config": asdict(model.config)}
    elif isinstance(model, BeliefWMv2):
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


def _v3_config(raw: dict[str, Any]) -> BeliefWMv3Config:
    return BeliefWMv3Config(
        encoder=EncoderConfig(**raw["encoder"]),
        predictor=ReweightingConfig(**raw["predictor"]),
        target=TargetConfig(**raw["target"]),
        prediction_slices=int(raw["prediction_slices"]),
        weights=BeliefWMv3Weights(**raw["weights"]),
    )


def _v4_config(raw: dict[str, Any]) -> BeliefWMv4Config:
    return BeliefWMv4Config(
        encoder=EncoderConfig(**raw["encoder"]),
        predictor=PrototypeConfig(**raw["predictor"]),
        target=TargetConfig(**raw["target"]),
        prediction_slices=int(raw["prediction_slices"]),
        weights=BeliefWMv4Weights(**raw["weights"]),
    )


def load_model(path: Path, device: torch.device | str = "cpu") -> WorldModel:
    """Read a model written by :func:`save_model`, in eval mode.

    Raises:
        ValueError: If the file is not a saved BeliefWMv1, BeliefWMv2, BeliefWMv3 or
            BeliefWMv4.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    kind = payload.get("format") if isinstance(payload, dict) else None
    model: WorldModel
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
    elif kind == FORMAT_V3:
        model = BeliefWMv3(_v3_config(payload["config"]))
    elif kind == FORMAT_V4:
        model = BeliefWMv4(_v4_config(payload["config"]))
    else:
        known = ", ".join([FORMAT, FORMAT_V2, FORMAT_V3, FORMAT_V4])
        raise ValueError(f"{path} is not a saved model (known formats: {known})")
    model = model.to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model
