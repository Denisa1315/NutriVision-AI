"""Unit tests for FoodPredictor and MobileNetV3-Small inference."""

from pathlib import Path
from PIL import Image
import pytest

from src.predict import FoodPredictor


MODELS_DIR = Path("backend/models")
TEST_DATA_DIR = Path("backend/data/food101_subset/test")


def test_model_loading_and_class_mapping():
    predictor = FoodPredictor(models_dir=MODELS_DIR)
    assert len(predictor.classes) == 10
    assert len(predictor.idx_to_class) == 10
    assert predictor.model.training is False


def test_missing_model_weights_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FoodPredictor(models_dir=tmp_path)


def test_prediction_on_real_test_image_and_rgb_conversion():
    sample_img = sorted((TEST_DATA_DIR / "pizza").glob("*.jpg"))[0]
    predictor = FoodPredictor(models_dir=MODELS_DIR)
    result = predictor.predict(sample_img)

    assert result["predicted_class"] in predictor.classes
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_3"]) == 3
    scores = [item["confidence"] for item in result["top_3"]]
    assert scores == sorted(scores, reverse=True)

    # Verify grayscale PIL image is converted to RGB without error
    with Image.open(sample_img) as img:
        gray_img = img.convert("L")
    gray_result = predictor.predict(gray_img)
    assert gray_result["predicted_class"] in predictor.classes


def test_low_confidence_warning_threshold():
    sample_img = sorted((TEST_DATA_DIR / "samosa").glob("*.jpg"))[0]
    predictor = FoodPredictor(models_dir=MODELS_DIR)
    result = predictor.predict(sample_img, confidence_threshold=0.9999)
    assert result["low_confidence_warning"] is True
    assert result["warning_message"] is not None


def test_invalid_or_missing_image_handling(tmp_path):
    predictor = FoodPredictor(models_dir=MODELS_DIR)
    with pytest.raises(FileNotFoundError):
        predictor.predict(tmp_path / "does_not_exist.jpg")

    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_text("not an image")
    with pytest.raises(ValueError):
        predictor.predict(bad_file)
