"""Backward-compatible module entry point for interactive play."""

import sys
from collections.abc import Sequence
from pathlib import Path

import chess
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_ai.cli import main as cli_main
from chess_ai.encoding import board_to_array
from chess_ai.model import ChessModel, load_model
from chess_ai.search import choose_move

__all__ = [
    "ChessModel",
    "board_to_array",
    "choose_black_move",
    "choose_move",
    "load_model",
]


def choose_black_move(board: chess.Board, model: nn.Module) -> chess.Move | None:
    """Compatibility wrapper; search always evaluates from the current side's view."""
    return choose_move(board, model)


def main(argv: Sequence[str] | None = None) -> int:
    return cli_main(["play", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
