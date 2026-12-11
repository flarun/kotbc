<div align="center">
  <img src="logo.jpg" alt="kotbc - King of the Bell Curve" width="350"/>
</div>

# KOTBC

KOTBC is a compact chess-AI research project. It trains a PyTorch value network from PGN game results and uses that network as the leaf evaluator in legal-move alpha-beta search. It is an educational prototype, not a competitive chess engine.

## Architecture

- `chess_ai/encoding.py` encodes a board as 18 rank-major 8×8 planes:
  - 12 planes for six piece types: signed ownership (`+1` Black, `-1` White) and occupancy.
  - One constant plane for side to move (`+1` White, `-1` Black).
  - Four constant planes for each color's king- and queen-side castling rights.
  - One plane marking the en-passant target square.
- `chess_ai/model.py` contains a 1,152 → 256 → 1 fully connected value network. Its hidden layer uses sigmoid activation; its output is a logit for White's game-result value. Training uses `BCEWithLogitsLoss` with win/draw/loss targets of `1.0`, `0.5`, and `0.0`.
- `chess_ai/data.py` streams PGN games and positions, adds each game's final position, shuffles training samples through a bounded buffer, and assigns whole games deterministically to train or validation splits so positions from one game do not leak across both.
- `chess_ai/search.py` provides negamax alpha-beta search with capture ordering and a bounded quiescence search. Terminal results are scored exactly, and neural evaluations are converted to the side-to-move perspective.
- `chess_ai/cli.py` provides training, interactive play, and color-balanced Stockfish benchmarking.

Current limitations: the network is a small MLP, not a policy/value or residual CNN; training uses final game results at every position; there is no self-play, MCTS, opening book, Elo harness, or repeated-position feature plane. These are potential follow-on experiments, not implemented features.

## Install

Use Python 3.10 or newer and install from the repository root:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
# Optional CPU-only PyTorch install; see pytorch.org for platform-specific options.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

CPU inference and training work without an accelerator. On supported Windows/Python versions, install the optional DirectML backend with:

```sh
python -m pip install -e ".[directml]"
```

The `auto` training device prefers DirectML when installed, then CUDA, then CPU. Choose `--device cpu`, `--device cuda`, or `--device directml` to request a specific backend.

## Prepare PGNs

Put `.pgn` files anywhere under a data directory; nested folders are searched recursively. Games without a decisive or drawn result are ignored. The repository ignores local PGNs and model checkpoints.

```text
data/
├── lichess/
│   └── games.pgn
└── tournament.pgn
```

## Train

```sh
python -m chess_ai train --data data --epochs 20 --batch-size 64 \
  --learning-rate 0.001 --validation-fraction 0.1 --seed 42 \
  --output models/kotbc.pt --device auto
```

The default checkpoint path is timestamped under `models/`. Checkpoints store CPU weights and training metadata. Older 12-plane checkpoints are accepted: their first-layer weights are expanded for the added state planes and remapped from the old transposed square layout. The prior model's `BCEWithLogitsLoss` was compatible with its raw-logit output, but its training data used the faulty square layout; retraining is recommended.

Training reports per-epoch training and validation loss and saves the weights from the best validation epoch. An empty train or validation split is reported as an error rather than silently proceeding.

## Play

```sh
python -m chess_ai play --model models/kotbc.pt --color black --depth 2
```

The default lets a person play White. Enter SAN (`Nf3`) or UCI (`g1f3`) moves; illegal moves are rejected. Use `--color white` to reverse sides. Search depth must be at least one.

The legacy script entry points are also retained:

```sh
python chess_ai/train.py --data data
python chess_ai/play.py --model models/kotbc.pt
python chess_ai/play_stockfish.py --model models/kotbc.pt --stockfish /path/to/stockfish
```

## Benchmark against Stockfish

Install Stockfish separately, then run:

```sh
python -m chess_ai benchmark --model models/kotbc.pt \
  --stockfish /path/to/stockfish --games 10 --depth 1 --stockfish-time 0.1
```

The AI alternates colors across games and the UCI engine is shut down even if a game fails. The summary includes the AI's wins, draws, losses, and fractional score; it does not calculate Elo or confidence intervals.

Every benchmark game is written to PGN. By default the run creates a timestamped file under `games/`; use `--pgn-output path/to/results.pgn` to choose another destination.

## Tests

```sh
python -m pytest
```

Tests cover square orientation and state planes, result labels, logits/checkpoints (including legacy migration), recursive PGN reading and game splits, search terminal handling, legal move input, and a short training loop.

## Repository layout

```text
kotbc/
├── chess_ai/
│   ├── data.py          # Streaming PGN iterable dataset
│   ├── encoding.py      # Board and result representation
│   ├── model.py         # Value network and checkpoint migration
│   ├── search.py        # Alpha-beta and quiescence search
│   ├── training.py      # Device, reproducibility, training loop
│   ├── cli.py           # train / play / benchmark commands
│   ├── train.py         # Legacy-compatible training entry point
│   ├── play.py          # Legacy-compatible play entry point
│   └── play_stockfish.py
├── tests/
├── pyproject.toml
└── README.md
```
