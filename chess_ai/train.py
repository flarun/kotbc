"""Backward-compatible module entry point for model training."""

import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_ai.cli import main as cli_main
from chess_ai.data import ChessPositionDataset
from chess_ai.encoding import board_to_array, result_to_value
from chess_ai.model import ChessModel, load_model, save_checkpoint
from chess_ai.training import train_model

__all__ = [
    "ChessModel",
    "ChessPositionDataset",
    "board_to_array",
    "load_model",
    "result_to_array",
    "save_checkpoint",
    "train_model",
]


def result_to_array(result: str) -> list[float]:
    return [result_to_value(result)]


def main(argv: Sequence[str] | None = None) -> int:
    return cli_main(["train", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
