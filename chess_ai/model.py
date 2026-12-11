"""Value network and checkpoint loading."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from chess_ai.encoding import INPUT_CHANNELS, PIECE_CHANNELS

CHECKPOINT_VERSION = 2
LEGACY_CHANNELS = 12
SQUARES = 64


class ChessModel(nn.Module):
    """Estimate the probability of a White win as a logit."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUT_CHANNELS * SQUARES, 256)
        self.fc2 = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, INPUT_CHANNELS * SQUARES)
        x = self.sigmoid(self.fc1(x))
        return self.fc2(x)


def _checkpoint_state(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a state dictionary.")
    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, Mapping) or "fc1.weight" not in state:
        raise ValueError("Checkpoint does not contain a compatible model state.")
    return state


def _migrate_legacy_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Expand v1 weights and transpose their legacy file/rank ordering."""
    legacy_weight = state["fc1.weight"]
    if legacy_weight.shape != (256, LEGACY_CHANNELS * SQUARES):
        return dict(state)

    migrated = dict(state)
    expanded = legacy_weight.new_zeros((256, INPUT_CHANNELS * SQUARES))
    legacy_planes = legacy_weight.reshape(256, LEGACY_CHANNELS, 8, 8)
    expanded_planes = expanded.reshape(256, INPUT_CHANNELS, 8, 8)
    expanded_planes[:, :PIECE_CHANNELS] = legacy_planes.transpose(2, 3)
    migrated["fc1.weight"] = expanded
    return migrated


def load_model(path: str | Path, device: torch.device | str = "cpu") -> ChessModel:
    """Load a current or legacy weights-only checkpoint onto ``device``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ChessModel()
    state = _migrate_legacy_state(_checkpoint_state(checkpoint))
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def save_checkpoint(
    model: ChessModel,
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Save portable CPU weights with format and training metadata."""
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, path)
