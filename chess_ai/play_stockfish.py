"""Backward-compatible module entry point for Stockfish benchmarking."""

import sys
from collections.abc import Sequence
from pathlib import Path

import chess
import chess.engine
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_ai.cli import main as cli_main, play_benchmark_game
from chess_ai.model import ChessModel, load_model
from chess_ai.search import choose_move

__all__ = ["ChessModel", "choose_move", "load_model", "play_game"]


def play_game(model: torch.nn.Module, engine: chess.engine.SimpleEngine) -> str:
    """Compatibility wrapper using the former AI-as-White benchmark setup."""
    return play_benchmark_game(model, engine, chess.WHITE, depth=1, stockfish_time=0.1)


def main(argv: Sequence[str] | None = None) -> int:
    return cli_main(["benchmark", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
