"""Unit tests for the nutritional database and calculation engine."""

import json
from pathlib import Path
import pytest

from src.nutrition import (
    calculate_macro_energy_distribution,
    calculate_nutrition,
    load_nutrition_db,
    validate_portion_size,
)


NUTRITION_CSV = Path("backend/data/nutrition.csv")
CLASS_NAMES_JSON = Path("backend/models/class_names.json")


def test_nutrition_db_loads_and_matches_model_classes():
    db = load_nutrition_db(NUTRITION_CSV)
    model_classes = set(json.loads(CLASS_NAMES_JSON.read_text())["classes"])
    assert set(db.index) == model_classes


def test_portion_scaling_and_default_serving():
    db = load_nutrition_db(NUTRITION_CSV)
    res_200 = calculate_nutrition("pizza", portion_size_g=200, db=db)
    assert res_200["portion_assumed"] is False
    assert res_200["estimated_nutrition"]["calories"] == pytest.approx(532.0, abs=0.1)

    res_default = calculate_nutrition("pizza", portion_size_g=None, db=db)
    assert res_default["portion_assumed"] is True
    assert res_default["portion_size_g"] > 0


def test_invalid_portion_and_unsupported_food():
    db = load_nutrition_db(NUTRITION_CSV)
    with pytest.raises(ValueError):
        validate_portion_size(0)
    with pytest.raises(ValueError):
        validate_portion_size(-50)
    with pytest.raises(ValueError):
        validate_portion_size(6000)
    with pytest.raises(ValueError):
        calculate_nutrition("sushi", portion_size_g=150, db=db)


def test_missing_nutrient_values_preserved_as_none():
    db = load_nutrition_db(NUTRITION_CSV).copy()
    db.loc["pizza", "fiber_per_100g"] = float("nan")
    res = calculate_nutrition("pizza", portion_size_g=100, db=db)
    assert res["estimated_nutrition"]["fiber_g"] is None


def test_macro_energy_distribution():
    dist = calculate_macro_energy_distribution(protein_g=10.0, carbs_g=20.0, fat_g=10.0)
    assert dist["protein_kcal"] == 40.0
    assert dist["carbohydrates_kcal"] == 80.0
    assert dist["fat_kcal"] == 90.0
    assert dist["protein_pct"] + dist["carbohydrates_pct"] + dist["fat_pct"] == pytest.approx(100.0, abs=0.2)
