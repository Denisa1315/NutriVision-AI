"""Dataset downloading, splitting, preprocessing, augmentation, and DataLoader setup.

This module prepares a 10-class subset of the Food-101 dataset without
downloading the full ~5 GB dataset archive. It fetches only the target
categories via the Hugging Face Datasets Server API, builds stratified
train/validation splits from the official Food-101 training split while
preserving the official test split, applies MobileNetV3-Small ImageNet
preprocessing, and generates exploratory visualizations.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


# Canonical Food-101 folder keys sorted alphabetically so indices match ImageFolder.
TARGET_CLASSES: list[str] = sorted([
    "pizza",
    "hamburger",
    "french_fries",
    "fried_rice",
    "omelette",
    "pancakes",
    "ice_cream",
    "samosa",
    "caesar_salad",
    "grilled_salmon",
])

DISPLAY_NAMES: dict[str, str] = {
    "caesar_salad": "Caesar Salad",
    "french_fries": "French Fries",
    "fried_rice": "Fried Rice",
    "grilled_salmon": "Grilled Salmon",
    "hamburger": "Hamburger",
    "ice_cream": "Ice Cream",
    "omelette": "Omelette",
    "pancakes": "Pancakes",
    "pizza": "Pizza",
    "samosa": "Samosa",
}

# ImageNet statistics expected by torchvision's MobileNetV3-Small pretrained weights.
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]
IMAGE_SIZE: int = 224

HF_DATASET_INFO_URL = "https://datasets-server.huggingface.co/info?dataset=ethz/food101"
HF_DATASET_FILTER_URL = "https://datasets-server.huggingface.co/filter"


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _http_get_bytes(url: str, timeout: int = 30, max_retries: int = 4) -> bytes:
    """Fetch raw bytes from a URL with exponential backoff on transient errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "NutriVision-AI/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_error}")


def _fetch_hf_label_mapping() -> dict[str, int]:
    """Retrieve the integer label IDs used by ethz/food101 on Hugging Face."""
    payload = json.loads(_http_get_bytes(HF_DATASET_INFO_URL).decode("utf-8"))
    names: list[str] = payload["dataset_info"]["default"]["features"]["label"]["names"]
    return {name: idx for idx, name in enumerate(names)}


def _fetch_class_image_records(
    hf_split: str,
    class_name: str,
    label_id: int,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Query image URLs for one Food-101 class using Hugging Face /filter pagination."""
    records: list[dict[str, Any]] = []
    offset = 0
    page_size = 100

    while True:
        batch_len = page_size if limit is None else min(page_size, limit - len(records))
        if batch_len <= 0:
            break

        query = urllib.parse.urlencode({
            "dataset": "ethz/food101",
            "config": "default",
            "split": hf_split,
            "where": f'"label"={label_id}',
            "offset": offset,
            "length": batch_len,
        })
        data = json.loads(_http_get_bytes(f"{HF_DATASET_FILTER_URL}?{query}").decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break

        for row_wrap in rows:
            row = row_wrap["row"]
            records.append({
                "class_name": class_name,
                "row_idx": row_wrap["row_idx"],
                "url": row["image"]["src"],
            })

        offset += len(rows)
        total_available = data.get("num_rows_total", 0)
        if offset >= total_available or (limit is not None and len(records) >= limit):
            break

    return records


def _download_and_validate_image(url: str, dest_path: Path) -> bool:
    """Download one JPEG image, validate it with Pillow, and save it as RGB."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    raw = _http_get_bytes(url, timeout=30, max_retries=4)
    with Image.open(BytesIO(raw)) as img:
        rgb_img = img.convert("RGB")
        rgb_img.save(dest_path, format="JPEG", quality=95)
    return True


def _download_split_records(
    records: list[dict[str, Any]],
    split_dir: Path,
    desc: str,
    max_workers: int = 8,
) -> list[tuple[Path, str]]:
    """Concurrently download a list of class image records into split_dir/<class>/."""
    tasks: list[tuple[str, Path, str]] = []
    for rec in records:
        class_name = rec["class_name"]
        filename = f"{class_name}_{rec['row_idx']:06d}.jpg"
        dest_path = split_dir / class_name / filename
        tasks.append((rec["url"], dest_path, class_name))

    saved_items: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_download_and_validate_image, url, dest): (dest, cls_name)
            for url, dest, cls_name in tasks
        }
        for future in tqdm(as_completed(future_map), total=len(future_map), desc=desc):
            dest, cls_name = future_map[future]
            future.result()
            saved_items.append((dest, cls_name))

    return saved_items


def is_dataset_ready(data_dir: Path) -> bool:
    """Check whether train, val, and test directories exist with all 10 classes."""
    for split_name in ("train", "val", "test"):
        split_dir = data_dir / split_name
        if not split_dir.is_dir():
            return False
        for cls_name in TARGET_CLASSES:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir() or not any(cls_dir.glob("*.jpg")):
                return False
    return True


def download_food101_subset(
    data_dir: str | Path,
    train_pool_per_class: int = 300,
    val_ratio: float = 0.2,
    test_per_class: int | None = None,
    seed: int = 42,
    max_workers: int = 8,
) -> Path:
    """Download only the 10 target Food-101 classes and build train/val/test splits.

    - Official Food-101 `train` split (750/class): downloads `train_pool_per_class`
      (default 300/class) and performs a stratified train/val split (80%/20% ->
      240 train + 60 val per class).
    - Official Food-101 `test` split (named `validation` in ethz/food101, 250/class):
      preserved intact as the held-out `test/` split (zero leakage).
    """
    data_path = Path(data_dir)
    if is_dataset_ready(data_path):
        print(f"Dataset already prepared at {data_path}; skipping download.")
        return data_path

    set_seed(seed)
    data_path.mkdir(parents=True, exist_ok=True)
    label_map = _fetch_hf_label_mapping()

    missing_classes = [cls for cls in TARGET_CLASSES if cls not in label_map]
    if missing_classes:
        raise ValueError(f"Classes not found in ethz/food101: {missing_classes}")

    print("Fetching image metadata for 10 Food-101 categories from Hugging Face...")
    train_pool_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []

    for cls_name in TARGET_CLASSES:
        label_id = label_map[cls_name]
        cls_train = _fetch_class_image_records(
            hf_split="train",
            class_name=cls_name,
            label_id=label_id,
            limit=train_pool_per_class,
        )
        cls_test = _fetch_class_image_records(
            hf_split="validation",  # Food-101's official 250/class test split
            class_name=cls_name,
            label_id=label_id,
            limit=test_per_class,
        )
        print(f"  -> {cls_name}: {len(cls_train)} train pool, {len(cls_test)} test")
        train_pool_records.extend(cls_train)
        test_records.extend(cls_test)

    # Stratified split on the downloaded official training pool prevents class imbalance
    # between training and validation while leaving the official test split untouched.
    train_labels = [rec["class_name"] for rec in train_pool_records]
    train_records, val_records = train_test_split(
        train_pool_records,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_labels,
    )

    _download_split_records(train_records, data_path / "train", "Downloading train split", max_workers)
    _download_split_records(val_records, data_path / "val", "Downloading val split", max_workers)
    _download_split_records(test_records, data_path / "test", "Downloading test split", max_workers)

    manifest = {
        "dataset": "ethz/food101 (10-class subset)",
        "classes": TARGET_CLASSES,
        "display_names": DISPLAY_NAMES,
        "seed": seed,
        "train_pool_per_class": train_pool_per_class,
        "val_ratio": val_ratio,
        "counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
    }
    (data_path / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Prepared dataset at {data_path}: "
        f"train={len(train_records)}, val={len(val_records)}, test={len(test_records)}"
    )
    return data_path


def get_transforms(image_size: int = IMAGE_SIZE) -> dict[str, transforms.Compose]:
    """Build training (augmented) and evaluation (deterministic) preprocessing pipelines.

    Why training-only augmentation?
    Random cropping, flipping, rotation, and color jitter teach the CNN invariance
    to camera angle, framing, and lighting during training. Validation and test images
    must remain deterministic so accuracy metrics measure true generalization.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        normalize,
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])

    return {
        "train": train_transform,
        "val": eval_transform,
        "test": eval_transform,
    }


def load_datasets(
    data_dir: str | Path,
    image_size: int = IMAGE_SIZE,
) -> dict[str, datasets.ImageFolder]:
    """Create PyTorch ImageFolder datasets for train, val, and test splits."""
    data_path = Path(data_dir)
    tfms = get_transforms(image_size=image_size)
    return {
        split: datasets.ImageFolder(root=data_path / split, transform=tfms[split])
        for split in ("train", "val", "test")
    }


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = IMAGE_SIZE,
    seed: int = 42,
    pin_memory: bool = False,
) -> tuple[dict[str, DataLoader], list[str]]:
    """Create reproducible PyTorch DataLoaders for train, val, and test splits."""
    image_datasets = load_datasets(data_dir=data_dir, image_size=image_size)
    class_names = image_datasets["train"].classes

    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloaders = {
        "train": DataLoader(
            image_datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker,
            generator=generator,
        ),
        "val": DataLoader(
            image_datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            image_datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
    return dataloaders, class_names


def analyze_class_distribution(
    data_dir: str | Path,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Compute per-class image counts across splits and optionally plot a bar chart."""
    data_path = Path(data_dir)
    rows: list[dict[str, Any]] = []

    for split in ("train", "val", "test"):
        split_dir = data_path / split
        for cls_name in TARGET_CLASSES:
            cls_dir = split_dir / cls_name
            count = len(list(cls_dir.glob("*.jpg"))) if cls_dir.is_dir() else 0
            rows.append({
                "class": cls_name,
                "display_name": DISPLAY_NAMES.get(cls_name, cls_name),
                "split": split,
                "count": count,
            })

    df = pd.DataFrame(rows)
    pivot_df = df.pivot(index="display_name", columns="split", values="count")[["train", "val", "test"]]
    pivot_df["total"] = pivot_df.sum(axis=1)

    print("\nClass Distribution Summary:")
    print(pivot_df.to_string())
    print(f"\nTotals -> train: {pivot_df['train'].sum()}, val: {pivot_df['val'].sum()}, test: {pivot_df['test'].sum()}")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(data=df, x="display_name", y="count", hue="split", ax=ax)
        ax.set_title("NutriVision AI — Food-101 Subset Class Distribution", fontsize=13, fontweight="bold")
        ax.set_xlabel("Food Category")
        ax.set_ylabel("Number of Images")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(out_file, dpi=150)
        plt.close(fig)

    return pivot_df


def visualize_sample_images(
    data_dir: str | Path,
    output_path: str | Path,
    split: str = "train",
    samples_per_class: int = 2,
    seed: int = 42,
) -> Path:
    """Save a grid of sample images from each food category for visual inspection."""
    rng = random.Random(seed)
    data_path = Path(data_dir) / split
    num_classes = len(TARGET_CLASSES)

    fig, axes = plt.subplots(
        num_classes,
        samples_per_class,
        figsize=(samples_per_class * 3.0, num_classes * 2.4),
    )
    if samples_per_class == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_idx, cls_name in enumerate(TARGET_CLASSES):
        image_files = sorted((data_path / cls_name).glob("*.jpg"))
        chosen = rng.sample(image_files, k=min(samples_per_class, len(image_files)))
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(chosen):
                with Image.open(chosen[col_idx]) as img:
                    ax.imshow(img.convert("RGB"))
                if col_idx == 0:
                    ax.set_title(DISPLAY_NAMES.get(cls_name, cls_name), fontsize=10, fontweight="bold", loc="left")

    fig.suptitle(f"NutriVision AI — Sample Images ({split} split)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def main() -> None:
    """CLI entrypoint to download, split, inspect, and verify the Food-101 subset."""
    parser = argparse.ArgumentParser(description="Prepare NutriVision AI Food-101 subset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/food101_subset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--train-pool-per-class", type=int, default=300)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    download_food101_subset(
        data_dir=args.data_dir,
        train_pool_per_class=args.train_pool_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    analyze_class_distribution(
        data_dir=args.data_dir,
        output_path=args.results_dir / "class_distribution.png",
    )
    sample_path = visualize_sample_images(
        data_dir=args.data_dir,
        output_path=args.results_dir / "sample_images.png",
        seed=args.seed,
    )
    print(f"Saved sample grid to {sample_path}")

    dataloaders, class_names = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    images, labels = next(iter(dataloaders["train"]))
    print(f"Verified DataLoader batch -> images: {tuple(images.shape)}, labels: {tuple(labels.shape)}")
    print(f"Classes ({len(class_names)}): {class_names}")


if __name__ == "__main__":
    main()
