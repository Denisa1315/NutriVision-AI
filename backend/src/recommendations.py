"""Curated health benefits lookup and rule-based recommendation engine.

Generates practical, conditional, explainable dietary recommendations based on
scaled nutrient values, portion size, and the user's selected goal without
using any external LLM or generative AI API.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_BENEFITS_JSON = Path("backend/data/health_benefits.json")

SUPPORTED_GOALS: tuple[str, ...] = (
    "General healthy eating",
    "Muscle gain",
    "Fat loss",
    "Weight maintenance",
)


def load_health_benefits(json_path: str | Path = DEFAULT_BENEFITS_JSON) -> dict[str, Any]:
    """Load the curated health benefits knowledge base."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Health benefits knowledge base not found: {path}")
    return json.loads(path.read_text())


def get_food_health_benefits(
    food_id: str,
    benefits_db: dict[str, Any] | None = None,
    json_path: str | Path = DEFAULT_BENEFITS_JSON,
) -> dict[str, Any]:
    """Retrieve health benefits, concerns, and preparation tips for a food_id."""
    db = benefits_db if benefits_db is not None else load_health_benefits(json_path)
    if food_id not in db:
        raise ValueError(f"No health benefits entry found for '{food_id}'.")
    return db[food_id]


def generate_recommendations(
    nutrition_result: dict[str, Any],
    user_goal: str = "General healthy eating",
    benefits_db: dict[str, Any] | None = None,
    json_path: str | Path = DEFAULT_BENEFITS_JSON,
) -> dict[str, Any]:
    """Generate explainable, rule-based dietary recommendations for a meal."""
    if user_goal not in SUPPORTED_GOALS:
        raise ValueError(
            f"Unsupported user goal '{user_goal}'. Choose from: {', '.join(SUPPORTED_GOALS)}"
        )

    food_id = nutrition_result["food_id"]
    portion_g = float(nutrition_result["portion_size_g"])
    nutrients = nutrition_result["estimated_nutrition"]
    health_info = get_food_health_benefits(food_id, benefits_db=benefits_db, json_path=json_path)

    calories = nutrients.get("calories")
    protein = nutrients.get("protein_g")
    carbs = nutrients.get("carbohydrates_g")
    fat = nutrients.get("fat_g")
    fiber = nutrients.get("fiber_g")
    sugar = nutrients.get("sugar_g")
    sodium = nutrients.get("sodium_mg")

    recommendations: list[str] = []

    # --- Nutrient-level rules (gracefully skip if a nutrient is missing/None) ---
    if protein is not None and protein < 12.0:
        recommendations.append(
            f"Low protein ({protein:.1f}g): pair this meal with a complementary lean protein "
            "source such as Greek yogurt, eggs, grilled chicken, tofu, or legumes."
        )
    elif protein is not None and protein >= 25.0:
        recommendations.append(
            f"Strong protein contribution ({protein:.1f}g), which supports satiety and muscle repair."
        )

    if fiber is not None and fiber < 3.0:
        recommendations.append(
            f"Low dietary fibre ({fiber:.1f}g): add non-starchy vegetables, a side salad, "
            "or whole-grain sides to improve fullness and digestive health."
        )

    if sodium is not None and sodium >= 600.0:
        recommendations.append(
            f"High sodium ({sodium:.0f}mg in {portion_g:.0f}g): balance the rest of your day "
            "with lower-sodium, potassium-rich whole foods (e.g., fresh fruit and steamed greens)."
        )

    if sugar is not None and sugar >= 15.0:
        recommendations.append(
            f"High sugar content ({sugar:.1f}g): keep portions moderate and avoid pairing "
            "with sweetened beverages to limit added-sugar spikes."
        )

    if fat is not None and fat >= 25.0:
        recommendations.append(
            f"Substantial fat content ({fat:.1f}g): consider lighter cooking methods "
            "(baking, grilling, or air-frying) or smaller portions."
        )

    # --- Goal-specific rules ---
    if user_goal == "Muscle gain":
        if protein is not None and protein < 25.0:
            recommendations.append(
                "Muscle gain goal: aim to include an extra 15–25g of protein alongside this meal "
                "(e.g., whey/plant shake, cottage cheese, or lean meat) to support muscle protein synthesis."
            )
        if carbs is not None and carbs < 20.0:
            recommendations.append(
                "Muscle gain goal: add a complex carbohydrate side (brown rice, oats, or sweet potato) "
                "if this is a post-workout meal."
            )
    elif user_goal == "Fat loss":
        if calories is not None and calories >= 450.0:
            suggested_g = round(portion_g * 0.75)
            recommendations.append(
                f"Fat loss goal: at ~{calories:.0f} kcal, reducing the portion from {portion_g:.0f}g "
                f"to ~{suggested_g}g and filling half the plate with leafy greens lowers energy density."
            )
        else:
            recommendations.append(
                "Fat loss goal: pair with high-volume, low-calorie vegetables to stay full longer."
            )
    elif user_goal == "Weight maintenance":
        recommendations.append(
            "Weight maintenance goal: balance this portion with vegetables and lean protein "
            "to keep daily energy intake steady without feeling restricted."
        )
    else:  # General healthy eating
        recommendations.append(
            "General healthy eating: aim for a balanced plate by combining this food with "
            "colourful vegetables and adequate hydration."
        )

    return {
        "user_goal": user_goal,
        "health_benefits": health_info["benefits"],
        "key_nutrients": health_info["key_nutrients"],
        "nutritional_concerns": health_info["nutritional_concerns"],
        "healthier_preparation": health_info["healthier_preparation"],
        "consumption_recommendations": health_info["consumption_recommendations"],
        "goal_based_recommendations": recommendations,
        "sources": health_info["sources"],
    }
