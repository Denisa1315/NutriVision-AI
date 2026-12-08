"""Food image inference module using the trained MobileNetV3-Small model.

Loads the saved weights, class-index mapping, and preprocessing configuration
once, then performs deterministic RGB preprocessing and softmax inference.
Note: Softmax probabilities are relative scores across the 10 supported food
categories and do not guarantee correctness or out-of-distribution detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

from src.model import build_mobilenet_v3_small, get_device


DEFAULT_CONFIDENCE_THRESHOLD = 0.60


class FoodPredictor:
    """Reusable inference wrapper around the trained MobileNetV3-Small classifier."""

    def __init__(
        self,
        models_dir: str | Path = Path("backend/models"),
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: torch.device | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.confidence_threshold = confidence_threshold
        self.device = device or get_device()

        model_path = self.models_dir / "food_model.pth"
        class_path = self.models_dir / "class_names.json"
        config_path = self.models_dir / "model_config.json"

        for required_path in (model_path, class_path, config_path):
            if not required_path.is_file():
                raise FileNotFoundError(f"Required model artifact not found: {required_path}")

        self.class_meta: dict[str, Any] = json.loads(class_path.read_text())
        self.model_config: dict[str, Any] = json.loads(config_path.read_text())

        self.classes: list[str] = self.class_meta["classes"]
        self.idx_to_class: dict[int, str] = {
            int(k): v for k, v in self.class_meta["idx_to_class"].items()
        }
        self.display_names: dict[str, str] = self.class_meta["display_names"]

        image_size = int(self.model_config["image_size"])
        mean = self.model_config["normalization"]["mean"]
        std = self.model_config["normalization"]["std"]

        # Exact deterministic preprocessing used during validation/testing.
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        self.model = build_mobilenet_v3_small(
            num_classes=len(self.classes),
            pretrained=False,
            freeze_backbone=False,
        )
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def preprocess_image(self, image_input: str | Path | Image.Image) -> torch.Tensor:
        """Load an image path or PIL Image, convert to RGB, and apply transforms."""
        if isinstance(image_input, Image.Image):
            rgb_image = image_input.convert("RGB")
        else:
            img_path = Path(image_input)
            if not img_path.is_file():
                raise FileNotFoundError(f"Image file not found: {img_path}")
            try:
                with Image.open(img_path) as img:
                    rgb_image = img.convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Invalid or corrupted image file '{img_path}': {exc}") from exc

        tensor = self.transform(rgb_image).unsqueeze(0)
        return tensor.to(self.device)

    def predict(
        self,
        image_input: str | Path | Image.Image,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run inference on a single food image and return top-3 predictions."""
        threshold = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        input_tensor = self.preprocess_image(image_input)

        with torch.inference_mode():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

        top_probs, top_indices = torch.topk(probs, k=min(3, len(self.classes)))
        top_3: list[dict[str, Any]] = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            class_id = self.idx_to_class[idx]
            top_3.append({
                "class_id": class_id,
                "display_name": self.display_names.get(class_id, class_id),
                "confidence": round(float(prob), 4),
            })

        best = top_3[0]
        low_confidence = best["confidence"] < threshold
        warning_message = None
        if low_confidence:
            warning_message = (
                f"Low confidence ({best['confidence']:.1%} < {threshold:.0%}). "
                "The model only recognizes 10 supported food categories, and softmax "
                "confidence does not guarantee correctness or out-of-distribution detection. "
                "Please verify or manually select the food category."
            )

        return {
            "predicted_class": best["class_id"],
            "predicted_name": best["display_name"],
            "confidence": best["confidence"],
            "top_3": top_3,
            "low_confidence_warning": low_confidence,
            "confidence_threshold": threshold,
            "warning_message": warning_message,
            "supported_classes_note": (
                "Model recognizes only 10 supported Food-101 categories: "
                + ", ".join(self.display_names[c] for c in self.classes)
            ),
        }


_PREDICTOR_CACHE: dict[tuple[str, str], FoodPredictor] = {}


def get_predictor(
    models_dir: str | Path = Path("backend/models"),
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> FoodPredictor:
    """Return a cached FoodPredictor instance so the model is loaded only once."""
    resolved = str(Path(models_dir).resolve())
    key = (resolved, f"{confidence_threshold:.4f}")
    if key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[key] = FoodPredictor(
            models_dir=models_dir,
            confidence_threshold=confidence_threshold,
        )
    return _PREDICTOR_CACHE[key]
