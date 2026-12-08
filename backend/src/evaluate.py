"""Evaluation pipeline for NutriVision AI on the held-out Food-101 test split.

Computes test accuracy, macro F1-score, macro precision, macro recall,
per-class classification report, confusion matrix heatmap, and sample
correct/incorrect prediction grids.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from tqdm import tqdm

from src.dataset import create_dataloaders, set_seed
from src.model import build_mobilenet_v3_small, get_device


def plot_confusion_matrix(
    cm: np.ndarray,
    display_labels: list[str],
    output_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        ax=ax,
    )
    ax.set_title("NutriVision AI — Test Set Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_sample_predictions(
    image_paths: list[str],
    y_true: list[int],
    y_pred: list[int],
    display_labels: list[str],
    output_path: Path,
    num_samples: int = 8,
) -> None:
    """Save a grid showing sample correct and incorrect test predictions."""
    correct_idx = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t == p][: num_samples // 2]
    wrong_idx = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p][: num_samples // 2]
    selected = correct_idx + wrong_idx
    if not selected:
        return

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes_flat = np.array(axes).reshape(-1)

    for ax in axes_flat:
        ax.axis("off")

    for plot_i, sample_i in enumerate(selected):
        ax = axes_flat[plot_i]
        with Image.open(image_paths[sample_i]) as img:
            ax.imshow(img.convert("RGB"))
        true_lbl = display_labels[y_true[sample_i]]
        pred_lbl = display_labels[y_pred[sample_i]]
        is_ok = y_true[sample_i] == y_pred[sample_i]
        color = "green" if is_ok else "red"
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl}", fontsize=9, color=color, fontweight="bold")

    fig.suptitle("NutriVision AI — Sample Test Predictions (Green=Correct, Red=Incorrect)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate trained MobileNetV3-Small on the held-out test dataset."""
    set_seed(seed)
    device = get_device()

    class_meta = json.loads((models_dir / "class_names.json").read_text())
    model_config = json.loads((models_dir / "model_config.json").read_text())
    class_names: list[str] = class_meta["classes"]
    display_labels = [class_meta["display_names"][c] for c in class_names]

    dataloaders, _ = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=model_config["image_size"],
        pin_memory=(device.type == "cuda"),
        seed=seed,
    )
    test_loader = dataloaders["test"]
    test_paths = [path for path, _ in test_loader.dataset.samples]

    model = build_mobilenet_v3_small(
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
    )
    state_dict = torch.load(models_dir / "food_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating test split"):
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=display_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=display_labels,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred)
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, display_labels, results_dir / "confusion_matrix.png")
    plot_sample_predictions(
        test_paths,
        y_true,
        y_pred,
        display_labels,
        results_dir / "sample_predictions.png",
    )

    metrics = {
        "test_samples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "classification_report": report_dict,
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n=== Test Set Evaluation Results ===")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Macro F1-Score  : {macro_f1:.4f}")
    print(f"Macro Precision : {macro_precision:.4f}")
    print(f"Macro Recall    : {macro_recall:.4f}")
    print("\nClassification Report:")
    print(report_text)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NutriVision AI food classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/food101_subset"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_model(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
