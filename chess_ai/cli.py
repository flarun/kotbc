"""Command-line entry points for training, playing, and benchmarking."""

import argparse
from datetime import datetime
from io import TextIOBase
from pathlib import Path
from typing import Sequence

import chess
import chess.engine
import chess.pgn
import torch

from chess_ai.data import ChessPositionDataset
from chess_ai.model import ChessModel, load_model, save_checkpoint
from chess_ai.search import choose_move
from chess_ai.training import seed_everything, select_device, train_model


def _train(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    device = select_device(args.device)
    print(f"Using device: {device}")

    training_data = ChessPositionDataset(
        args.data, "train", args.validation_fraction, args.seed
    )
    validation_data = ChessPositionDataset(
        args.data, "validation", args.validation_fraction, args.seed
    )
    model = ChessModel().to(device)
    history = train_model(
        model,
        training_data,
        validation_data,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        device,
    )

    output = args.output or Path("models") / f"kotbc_{datetime.now():%Y%m%d_%H%M%S}.pt"
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        model,
        output,
        {
            "data_directory": str(args.data.resolve()),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "best_validation_loss": min(row["validation_loss"] for row in history),
        },
    )
    print(f"Saved model: {output}")
    return 0


def _parse_legal_move(board: chess.Board, move_text: str) -> chess.Move:
    try:
        move = board.parse_san(move_text)
    except ValueError:
        move = chess.Move.from_uci(move_text)
    if move not in board.legal_moves:
        raise ValueError("Move is not legal in the current position.")
    return move


def _play(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    ai_color = chess.WHITE if args.color == "white" else chess.BLACK
    board = chess.Board()
    resignation_result = None

    while not board.is_game_over(claim_draw=True):
        print(board)
        print("-" * 20)
        if board.turn == ai_color:
            move = choose_move(board, model, args.depth)
            if move is None:
                break
            print(f"AI plays: {board.san(move)} ({move.uci()})")
            board.push(move)
            continue

        move_text = input("Your move (SAN or UCI; type 'quit' to resign): ").strip()
        if move_text.lower() in {"quit", "resign"}:
            resignation_result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        try:
            move = _parse_legal_move(board, move_text)
        except ValueError as error:
            print(f"Invalid move: {error}")
            continue
        board.push(move)

    print(f"Game over: {resignation_result or board.result(claim_draw=True)}")
    return 0


def play_benchmark_game(
    model: torch.nn.Module,
    engine: chess.engine.SimpleEngine,
    ai_color: chess.Color,
    depth: int,
    stockfish_time: float,
    pgn_file: TextIOBase | None = None,
    game_number: int = 1,
) -> str:
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        if board.turn == ai_color:
            move = choose_move(board, model, depth)
            if move is None:
                break
        else:
            move = engine.play(board, chess.engine.Limit(time=stockfish_time)).move
            if move is None:
                raise RuntimeError("Stockfish returned no move before the game ended.")
        board.push(move)
    result = board.result(claim_draw=True)
    if pgn_file is not None:
        _write_benchmark_game(board, result, ai_color, game_number, pgn_file)
    return result


def _write_benchmark_game(
    board: chess.Board,
    result: str,
    ai_color: chess.Color,
    game_number: int,
    pgn_file: TextIOBase,
) -> None:
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "KOTBC vs Stockfish"
    game.headers["Round"] = str(game_number)
    game.headers["White"] = "KOTBC" if ai_color == chess.WHITE else "Stockfish"
    game.headers["Black"] = "Stockfish" if ai_color == chess.WHITE else "KOTBC"
    game.headers["Result"] = result
    print(game, file=pgn_file, end="\n\n")


def _benchmark(args: argparse.Namespace) -> int:
    if args.games < 1:
        raise ValueError("Number of games must be positive.")
    if args.stockfish_time <= 0:
        raise ValueError("Stockfish time per move must be positive.")

    model = load_model(args.model)
    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    ai_record = {"win": 0, "draw": 0, "loss": 0}
    pgn_output = args.pgn_output or Path("games") / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.pgn"
    pgn_output = pgn_output.expanduser()
    pgn_output.parent.mkdir(parents=True, exist_ok=True)
    engine = chess.engine.SimpleEngine.popen_uci(str(args.stockfish))
    try:
        with pgn_output.open("w", encoding="utf-8") as pgn_file:
            for game_number in range(args.games):
                ai_color = chess.WHITE if game_number % 2 == 0 else chess.BLACK
                result = play_benchmark_game(
                    model,
                    engine,
                    ai_color,
                    args.depth,
                    args.stockfish_time,
                    pgn_file,
                    game_number + 1,
                )
                results[result] += 1
                if result == "1/2-1/2":
                    ai_record["draw"] += 1
                elif (result == "1-0") == (ai_color == chess.WHITE):
                    ai_record["win"] += 1
                else:
                    ai_record["loss"] += 1
                print(f"Game {game_number + 1}: AI as {'White' if ai_color else 'Black'}: {result}")
    finally:
        engine.quit()

    print(f"Results after {args.games} games: {results}")
    score = (ai_record["win"] + ai_record["draw"] / 2) / args.games
    print(f"AI W/D/L: {ai_record}; score: {score:.1%}")
    print(f"Saved PGNs: {pgn_output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kotbc", description="Train and play the KOTBC chess AI.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train a value network from PGN files.")
    train_parser.add_argument("--data", type=Path, required=True, help="Directory containing PGN files.")
    train_parser.add_argument("--output", type=Path, help="Checkpoint path (defaults to models/).")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--validation-fraction", type=float, default=0.1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda", "directml"), default="auto")
    train_parser.set_defaults(handler=_train)

    play_parser = commands.add_parser("play", help="Play an interactive game against a checkpoint.")
    play_parser.add_argument("--model", type=Path, required=True)
    play_parser.add_argument("--color", choices=("white", "black"), default="black")
    play_parser.add_argument("--depth", type=int, default=1)
    play_parser.set_defaults(handler=_play)

    benchmark_parser = commands.add_parser("benchmark", help="Play color-balanced games against Stockfish.")
    benchmark_parser.add_argument("--model", type=Path, required=True)
    benchmark_parser.add_argument("--stockfish", type=Path, required=True, help="Path to the Stockfish executable.")
    benchmark_parser.add_argument("--games", type=int, default=10)
    benchmark_parser.add_argument("--depth", type=int, default=1)
    benchmark_parser.add_argument("--stockfish-time", type=float, default=0.1)
    benchmark_parser.add_argument("--pgn-output", type=Path, help="PGN destination (defaults to games/).")
    benchmark_parser.set_defaults(handler=_benchmark)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "depth", 1) < 1:
        parser.error("--depth must be at least 1.")
    if args.command == "train" and not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1.")
    return args.handler(args)
