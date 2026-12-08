"""Unit tests for health benefits lookup and rule-based recommendations."""

from pathlib import Path
import pytest

from src.nutrition import calculate_nutrition, load_nutrition_db
from src.recommendations import (
    SUPPORTED_GOALS,
    generate_recommendations,
    get_food_health_benefits,
    load_health_benefits,
)


BENEFITS_JSON = Path("backend/data/health_benefits.json")
NUTRITION_CSV = Path("backend/data/nutrition.csv")


def test_health_benefits_retrieval_for_all_classes():
    benefits_db = load_health_benefits(BENEFITS_JSON)
    nutrition_db = load_nutrition_db(NUTRITION_CSV)
    for food_id in nutrition_db.index:
        info = get_food_health_benefits(food_id, benefits_db=benefits_db)
        assert len(info["benefits"]) >= 3
        assert len(info["nutritional_concerns"]) >= 1


def test_recommendations_across_all_user_goals():
    nutrition_db = load_nutrition_db(NUTRITION_CSV)
    benefits_db = load_health_benefits(BENEFITS_JSON)
    nut = calculate_nutrition("french_fries", portion_size_g=200, db=nutrition_db)

    outputs = {}
    for goal in SUPPORTED_GOALS:
        rec = generate_recommendations(nut, user_goal=goal, benefits_db=benefits_db)
        assert rec["user_goal"] == goal
        assert len(rec["goal_based_recommendations"]) >= 2
        outputs[goal] = rec["goal_based_recommendations"]

    assert outputs["Muscle gain"] != outputs["Fat loss"]


def test_recommendations_handle_missing_nutrients():
    benefits_db = load_health_benefits(BENEFITS_JSON)
    partial_nutrition = {
        "food_id": "omelette",
        "portion_size_g": 150.0,
        "estimated_nutrition": {
            "calories": None,
            "protein_g": None,
            "carbohydrates_g": None,
            "fat_g": None,
            "fiber_g": None,
            "sugar_g": None,
            "sodium_mg": None,
        },
    }
    rec = generate_recommendations(
        partial_nutrition,
        user_goal="General healthy eating",
        benefits_db=benefits_db,
    )
    assert len(rec["goal_based_recommendations"]) >= 1
