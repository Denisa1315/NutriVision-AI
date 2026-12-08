"""Training pipeline for NutriVision AI MobileNetV3-Small food classifier.

Implements:
- Cross-entropy loss and Adam optimizer
- Transfer learning with frozen backbone followed by optional fine-tuning
- Early stopping to prevent overfitting
- Automatic CUDA / Apple MPS / CPU device selection
- Best-model checkpointing and metadata export for reproducible inference
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    DISPLAY_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    create_dataloaders,
    download_food101_subset,
    set_seed,
)
from src.model import (
    build_mobilenet_v3_small,
    count_parameters,
    get_device,
    unfreeze_last_feature_block,
)


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


def plot_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title("Loss per Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    ax2.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
    ax2.set_title("Accuracy per Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("NutriVision AI — MobileNetV3-Small Training Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    epochs: int = 8,
    fine_tune_epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1e-3,
    fine_tune_lr: float = 1e-4,
    patience: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train MobileNetV3-Small on Food-101 subset and export best model & metadata."""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    download_food101_subset(data_dir=data_dir, seed=seed)
    dataloaders, class_names = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        pin_memory=(device.type == "cuda"),
        seed=seed,
    )

    model = build_mobilenet_v3_small(
        num_classes=len(class_names),
        pretrained=True,
        freeze_backbone=True,
    ).to(device)
    print(f"Initial parameters (frozen backbone): {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )
    early_stopping = EarlyStopping(patience=patience)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    start_time = time.time()

    # Stage 1: Train classification head with frozen feature extractor.
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model, dataloaders["train"], criterion, device, optimizer,
            desc=f"Epoch {epoch}/{epochs} [Train]",
        )
        val_loss, val_acc = _run_epoch(
            model, dataloaders["val"], criterion, device, optimizer=None,
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        if early_stopping.step(val_loss):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    # Stage 2 (optional): Unfreeze final feature block for gentle fine-tuning.
    if fine_tune_epochs > 0:
        print(f"\nUnfreezing final feature block for {fine_tune_epochs} fine-tuning epochs...")
        model.load_state_dict(best_weights)
        unfreeze_last_feature_block(model)
        print(f"Fine-tuning parameters: {count_parameters(model)}")

        ft_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=fine_tune_lr,
        )
        for ft_epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = _run_epoch(
                model, dataloaders["train"], criterion, device, ft_optimizer,
                desc=f"Fine-tune {ft_epoch}/{fine_tune_epochs} [Train]",
            )
            val_loss, val_acc = _run_epoch(
                model, dataloaders["val"], criterion, device, optimizer=None,
                desc=f"Fine-tune {ft_epoch}/{fine_tune_epochs} [Val]",
            )
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(
                f"Fine-tune {ft_epoch:02d}/{fine_tune_epochs:02d} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_weights = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start_time
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save best model weights
    model_path = models_dir / "food_model.pth"
    torch.save(best_weights, model_path)

    # Save exact class-index mapping for inference
    class_mapping = {
        "classes": class_names,
        "class_to_idx": {name: idx for idx, name in enumerate(class_names)},
        "idx_to_class": {str(idx): name for idx, name in enumerate(class_names)},
        "display_names": {name: DISPLAY_NAMES.get(name, name) for name in class_names},
    }
    (models_dir / "class_names.json").write_text(json.dumps(class_mapping, indent=2))

    # Save preprocessing & model configuration metadata
    model_config = {
        "architecture": "mobilenet_v3_small",
        "pretrained_weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "num_classes": len(class_names),
        "image_size": IMAGE_SIZE,
        "normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "training": {
            "epochs_requested": epochs,
            "fine_tune_epochs": fine_tune_epochs,
            "epochs_completed": len(history["train_loss"]),
            "batch_size": batch_size,
            "lr": lr,
            "fine_tune_lr": fine_tune_lr,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "seed": seed,
            "device": str(device),
            "best_val_accuracy": round(best_val_acc, 4),
            "training_time_seconds": round(elapsed, 2),
        },
    }
    (models_dir / "model_config.json").write_text(json.dumps(model_config, indent=2))

    plot_training_curves(history, results_dir / "training_curves.png")
    print(f"\nTraining complete in {elapsed:.1f}s. Best Val Accuracy: {best_val_acc:.4f}")
    print(f"Saved model to {model_path}")

    return {"history": history, "best_val_accuracy": best_val_acc, "config": model_config}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NutriVision AI food classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/food101_subset"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
