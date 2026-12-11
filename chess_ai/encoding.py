"""Board and game-result encodings used by training and inference."""

import chess
import numpy as np

PIECE_CHANNELS = 12
SIDE_TO_MOVE_CHANNEL = 12
WHITE_KINGSIDE_CASTLING_CHANNEL = 13
WHITE_QUEENSIDE_CASTLING_CHANNEL = 14
BLACK_KINGSIDE_CASTLING_CHANNEL = 15
BLACK_QUEENSIDE_CASTLING_CHANNEL = 16
EN_PASSANT_CHANNEL = 17
INPUT_CHANNELS = 18

CASTLING_PLANES = (
    (WHITE_KINGSIDE_CASTLING_CHANNEL, chess.WHITE, True),
    (WHITE_QUEENSIDE_CASTLING_CHANNEL, chess.WHITE, False),
    (BLACK_KINGSIDE_CASTLING_CHANNEL, chess.BLACK, True),
    (BLACK_QUEENSIDE_CASTLING_CHANNEL, chess.BLACK, False),
)


def board_to_array(board: chess.Board) -> np.ndarray:
    """Encode a standard chess position as 18 rank-major feature planes."""
    features = np.zeros((INPUT_CHANNELS, 8, 8), dtype=np.float32)

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue

        rank = chess.square_rank(square)
        file = chess.square_file(square)
        piece_index = piece.piece_type - chess.PAWN
        features[piece_index * 2, rank, file] = 1.0 if piece.color == chess.BLACK else -1.0
        features[piece_index * 2 + 1, rank, file] = 1.0

    features[SIDE_TO_MOVE_CHANNEL].fill(1.0 if board.turn else -1.0)
    for channel, color, kingside in CASTLING_PLANES:
        has_right = (
            board.has_kingside_castling_rights(color)
            if kingside
            else board.has_queenside_castling_rights(color)
        )
        if has_right:
            features[channel].fill(1.0)

    if board.ep_square is not None:
        features[EN_PASSANT_CHANNEL, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    return features


def result_to_value(result: str) -> float:
    """Return a White-perspective value target for a PGN result."""
    values = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
    try:
        return values[result]
    except KeyError as error:
        raise ValueError(f"Unsupported game result: {result!r}") from error
