"""Training, validation, and device selection for the chess value model."""

import random
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset


def select_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if requested == "directml":
        try:
            import torch_directml
        except ImportError as error:
            raise RuntimeError("DirectML was requested but torch-directml is not installed.") from error
        return torch_directml.device()
    if requested != "auto":
        raise ValueError(f"Unsupported device: {requested}")

    try:
        import torch_directml
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch_directml.device()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    sample_count = 0

    for features, labels in batches:
        features = features.to(device)
        labels = labels.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

        count = labels.shape[0]
        total_loss += loss.item() * count
        sample_count += count

    if sample_count == 0:
        raise ValueError("The selected dataset split contains no labeled positions.")
    return total_loss / sample_count


def train_model(
    model: nn.Module,
    training_data: IterableDataset[tuple[torch.Tensor, torch.Tensor]],
    validation_data: IterableDataset[tuple[torch.Tensor, torch.Tensor]],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> list[dict[str, float]]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs and batch_size must be positive; learning_rate must be greater than zero.")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(training_data, batch_size=batch_size)
    validation_loader = DataLoader(validation_data, batch_size=batch_size)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, criterion, device, optimizer)
        validation_loss = _run_epoch(model, validation_loader, criterion, device)
        history.append(
            {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": validation_loss}
        )
        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training completed without a best validation checkpoint.")
    model.load_state_dict(best_state)
    return history
