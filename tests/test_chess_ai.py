import random
from io import StringIO

import chess
import chess.pgn
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import IterableDataset

from chess_ai.cli import _parse_legal_move, _write_benchmark_game, build_parser
from chess_ai.data import ChessPositionDataset
from chess_ai.encoding import board_to_array, result_to_value
from chess_ai.model import ChessModel, load_model, save_checkpoint
from chess_ai.search import choose_move
from chess_ai.training import train_model


def test_board_encoding_uses_rank_file_order_and_piece_colors():
    board = chess.Board()
    features = board_to_array(board)

    assert features.shape == (18, 8, 8)
    assert features[10, 0, 4] == -1.0
    assert features[11, 0, 4] == 1.0
    assert features[10, 7, 4] == 1.0
    assert features[11, 7, 4] == 1.0
    assert features[11, 4, 0] == 0.0
    assert np.count_nonzero(features[:12]) == 64


def test_encoding_includes_side_to_move_castling_and_en_passant():
    board = chess.Board()
    initial = board_to_array(board)
    assert np.all(initial[12] == 1.0)
    assert np.all(initial[13:17] == 1.0)
    assert not initial[17].any()

    board.push_uci("e2e4")
    after_e4 = board_to_array(board)
    assert np.all(after_e4[12] == -1.0)
    assert after_e4[17, 2, 4] == 1.0


@pytest.mark.parametrize(
    ("result", "expected"),
    [("1-0", 1.0), ("1/2-1/2", 0.5), ("0-1", 0.0)],
)
def test_result_targets(result, expected):
    assert result_to_value(result) == expected


def test_unknown_game_result_is_rejected():
    with pytest.raises(ValueError, match="Unsupported game result"):
        result_to_value("*")


def test_model_returns_logits_for_bce_with_logits():
    model = ChessModel()
    model.fc1.weight.data.zero_()
    model.fc1.bias.data.zero_()
    model.fc2.weight.data.zero_()
    model.fc2.bias.data.fill_(2.0)

    logits = model(torch.zeros((2, 18, 8, 8)))

    assert logits.shape == (2, 1)
    assert torch.all(logits == 2.0)


def test_checkpoint_roundtrip_and_legacy_coordinate_migration(tmp_path):
    model = ChessModel()
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(model, checkpoint_path, {"seed": 3})
    loaded = load_model(checkpoint_path)
    assert torch.equal(model.fc1.weight, loaded.fc1.weight)

    old_weight = torch.arange(256 * 12 * 64, dtype=torch.float32).reshape(256, 12 * 64)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "fc1.weight": old_weight,
            "fc1.bias": torch.zeros(256),
            "fc2.weight": torch.zeros((1, 256)),
            "fc2.bias": torch.zeros(1),
        },
        legacy_path,
    )
    migrated = load_model(legacy_path)
    legacy_planes = old_weight.reshape(256, 12, 8, 8)
    current_planes = migrated.fc1.weight.reshape(256, 18, 8, 8)
    assert current_planes[0, 0, 1, 0] == legacy_planes[0, 0, 0, 1]
    assert not current_planes[:, 12:].any()


def test_dataset_streams_recursive_pgns_and_splits_by_game(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    first = chess.pgn.Game()
    first.headers["Result"] = "1-0"
    first.add_main_variation(chess.Move.from_uci("e2e4"))
    second = chess.pgn.Game()
    second.headers["Result"] = "0-1"
    second.add_main_variation(chess.Move.from_uci("d2d4"))
    (nested / "games.pgn").write_text(f"{first}\n\n{second}\n", encoding="utf-8")

    seed = 42
    assert random.Random(seed).random() >= 0.5
    assert random.Random(seed + 1).random() < 0.5
    training = list(ChessPositionDataset(tmp_path, "train", 0.5, seed))
    validation = list(ChessPositionDataset(tmp_path, "validation", 0.5, seed))

    assert len(training) == len(validation) == 2
    assert {label.item() for _, label in training} == {1.0}
    assert {label.item() for _, label in validation} == {0.0}
    assert any(features[1, 1, 4] == 1.0 for features, _ in training)


def test_dataset_rejects_missing_pgns(tmp_path):
    with pytest.raises(FileNotFoundError, match="No .pgn files"):
        ChessPositionDataset(tmp_path, "train")


class ConstantValueModel(nn.Module):
    def forward(self, features):
        return torch.zeros((features.shape[0], 1), device=features.device)


class MaterialValueModel(nn.Module):
    def forward(self, features):
        piece_values = features.new_tensor([1.0, 3.0, 3.0, 5.0, 9.0, 0.0])
        ownership = features[:, 0:12:2].sum(dim=(2, 3))
        white_material = -(ownership * piece_values).sum(dim=1, keepdim=True)
        return white_material / 10.0


def test_alpha_beta_search_finds_mate_and_restores_board():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    original_fen = board.fen()

    move = choose_move(board, ConstantValueModel(), depth=1)

    assert move is not None
    board.push(move)
    assert board.is_checkmate()
    board.pop()
    assert board.fen() == original_fen


def test_search_uses_white_evaluation_from_blacks_perspective():
    board = chess.Board("3rk3/8/8/8/3Q4/8/8/4K3 b - - 0 1")

    move = choose_move(board, MaterialValueModel(), depth=1)

    assert move == chess.Move.from_uci("d8d4")


def test_move_parser_rejects_illegal_uci():
    with pytest.raises(ValueError, match="not legal"):
        _parse_legal_move(chess.Board(), "e2e5")


def test_benchmark_pgn_records_players_result_and_moves():
    board = chess.Board()
    board.push_uci("e2e4")
    destination = StringIO()

    _write_benchmark_game(board, "1-0", chess.WHITE, 2, destination)

    game = chess.pgn.read_game(StringIO(destination.getvalue()))
    assert game is not None
    assert game.headers["Round"] == "2"
    assert game.headers["White"] == "KOTBC"
    assert game.headers["Black"] == "Stockfish"
    assert game.headers["Result"] == "1-0"
    assert list(game.mainline_moves()) == [chess.Move.from_uci("e2e4")]


class TinyDataset(IterableDataset):
    def __iter__(self):
        yield torch.zeros((18, 8, 8)), torch.tensor([1.0])
        yield torch.ones((18, 8, 8)), torch.tensor([0.0])


def test_training_runs_train_and_validation_epochs():
    model = ChessModel()

    history = train_model(
        model,
        TinyDataset(),
        TinyDataset(),
        epochs=2,
        batch_size=2,
        learning_rate=0.001,
        device=torch.device("cpu"),
    )

    assert len(history) == 2
    assert all(row["validation_loss"] >= 0 for row in history)


def test_dataset_rejects_invalid_validation_split(tmp_path):
    with pytest.raises(ValueError, match="validation_fraction"):
        ChessPositionDataset(tmp_path, "train", validation_fraction=0.0)


def test_cli_exposes_train_play_and_benchmark_commands():
    parser = build_parser()

    train_args = parser.parse_args(["train", "--data", "data"])
    play_args = parser.parse_args(["play", "--model", "model.pt"])
    benchmark_args = parser.parse_args(
        ["benchmark", "--model", "model.pt", "--stockfish", "stockfish"]
    )

    assert train_args.command == "train"
    assert play_args.color == "black"
    assert benchmark_args.games == 10
    assert benchmark_args.pgn_output is None
