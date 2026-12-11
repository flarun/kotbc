"""Streaming PGN dataset split by game rather than by position."""

import random
from collections.abc import Iterator
from pathlib import Path

import chess
import chess.pgn
import torch
from torch.utils.data import IterableDataset, get_worker_info

from chess_ai.encoding import board_to_array, result_to_value

VALID_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})


def discover_pgn_files(data_folder: str | Path) -> list[Path]:
    folder = Path(data_folder).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"PGN data directory does not exist: {folder}")
    files = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() == ".pgn")
    if not files:
        raise FileNotFoundError(f"No .pgn files found under: {folder}")
    return files


class ChessPositionDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Stream pre-move positions and game-result labels from PGN files."""

    def __init__(
        self,
        data_folder: str | Path,
        split: str,
        validation_fraction: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'.")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")

        self.files = discover_pgn_files(data_folder)
        self.split = split
        self.validation_fraction = validation_fraction
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        positions = self._iter_positions()
        if self.split == "validation":
            yield from positions
            return

        rng = random.Random(self.seed + self.epoch)
        buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
        for position in positions:
            if len(buffer) < 512:
                buffer.append(position)
                continue
            selected = rng.randrange(len(buffer))
            yield buffer[selected]
            buffer[selected] = position
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))
        self.epoch += 1

    def _iter_positions(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        worker_count = worker_info.num_workers if worker_info else 1
        game_index = 0

        for path in self.files:
            with path.open(encoding="utf-8", errors="replace") as pgn_file:
                while (game := chess.pgn.read_game(pgn_file)) is not None:
                    current_index = game_index
                    game_index += 1
                    if current_index % worker_count != worker_id:
                        continue

                    belongs_to_validation = random.Random(self.seed + current_index).random() < self.validation_fraction
                    if belongs_to_validation != (self.split == "validation"):
                        continue

                    result = game.headers.get("Result", "*")
                    if result not in VALID_RESULTS:
                        continue

                    target = result_to_value(result)
                    board = game.board()
                    for move in game.mainline_moves():
                        yield self._position(board, target)
                        board.push(move)
                    yield self._position(board, target)

    @staticmethod
    def _position(board: chess.Board, target: float) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.from_numpy(board_to_array(board))
        label = torch.tensor([target], dtype=torch.float32)
        return features, label
