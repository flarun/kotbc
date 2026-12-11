"""Alpha-beta search using the value network as a leaf evaluator."""

import chess
import torch
from torch import nn

from chess_ai.encoding import board_to_array

QUIESCENCE_LIMIT = 6
WIN_SCORE = 2.0


def _terminal_score(board: chess.Board) -> float | None:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    return WIN_SCORE if outcome.winner == board.turn else -WIN_SCORE


def _evaluate_for_turn(board: chess.Board, model: nn.Module) -> float:
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    features = torch.from_numpy(board_to_array(board)).unsqueeze(0).to(device)
    with torch.no_grad():
        white_probability = torch.sigmoid(model(features)).item()
    white_score = 2.0 * white_probability - 1.0
    return white_score if board.turn == chess.WHITE else -white_score


def _ordered_moves(board: chess.Board, captures_only: bool = False) -> list[chess.Move]:
    moves = list(board.generate_legal_captures() if captures_only else board.legal_moves)
    return sorted(
        moves,
        key=lambda move: (
            board.is_capture(move),
            move.promotion is not None,
        ),
        reverse=True,
    )


def _quiescence(
    board: chess.Board,
    model: nn.Module,
    alpha: float,
    beta: float,
    remaining: int,
) -> float:
    terminal = _terminal_score(board)
    if terminal is not None:
        return terminal
    if remaining == 0:
        return _evaluate_for_turn(board, model)

    in_check = board.is_check()
    stand_pat = _evaluate_for_turn(board, model)
    if not in_check:
        if stand_pat >= beta:
            return stand_pat
        alpha = max(alpha, stand_pat)

    moves = _ordered_moves(board, captures_only=not in_check)
    for move in moves:
        board.push(move)
        try:
            score = -_quiescence(board, model, -beta, -alpha, remaining - 1)
        finally:
            board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha if not in_check or moves else -1.0


def _negamax(
    board: chess.Board,
    model: nn.Module,
    depth: int,
    alpha: float,
    beta: float,
) -> float:
    terminal = _terminal_score(board)
    if terminal is not None:
        return terminal
    if depth <= 0:
        return _quiescence(board, model, alpha, beta, QUIESCENCE_LIMIT)

    for move in _ordered_moves(board):
        board.push(move)
        try:
            score = -_negamax(board, model, depth - 1, -beta, -alpha)
        finally:
            board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha


def choose_move(board: chess.Board, model: nn.Module, depth: int = 1) -> chess.Move | None:
    """Choose the best legal move at the requested alpha-beta depth."""
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")
    if board.is_game_over(claim_draw=True):
        return None

    best_move = None
    best_score = float("-inf")
    alpha = float("-inf")
    beta = float("inf")
    for move in _ordered_moves(board):
        board.push(move)
        try:
            score = -_negamax(board, model, depth - 1, -beta, -alpha)
        finally:
            board.pop()
        if score > best_score:
            best_score = score
            best_move = move
        alpha = max(alpha, score)
    return best_move
