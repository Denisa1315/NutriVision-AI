"""Integrated NutriVision AI backend pipeline and CLI demonstration.

Connects:
Food image -> Preprocessing -> MobileNetV3 prediction -> (Optional manual override)
-> Portion size -> Nutrition calculation -> Health benefits -> Recommendations.

Separates image inference from nutrition/recommendation computation so that
changing portion size, user goal, or food override does not re-run the CNN.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

from src.nutrition import calculate_nutrition, load_nutrition_db
from src.predict import DEFAULT_CONFIDENCE_THRESHOLD, get_predictor
from src.recommendations import (
    SUPPORTED_GOALS,
    generate_recommendations,
    load_health_benefits,
)


LIMITATIONS: list[str] = [
    "Recognizes a single dominant food item from 10 supported Food-101 categories.",
    "Cannot estimate exact food weight, hidden ingredients, or cooking oil from an image.",
    "Cannot detect multiple distinct food items on one plate.",
    "Softmax confidence does not guarantee correctness on out-of-distribution images.",
]


class NutriVisionPipeline:
    """Reusable backend pipeline ready for CLI or Streamlit integration."""

    def __init__(
        self,
        models_dir: str | Path = Path("backend/models"),
        nutrition_csv: str | Path = Path("backend/data/nutrition.csv"),
        benefits_json: str | Path = Path("backend/data/health_benefits.json"),
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.predictor = get_predictor(
            models_dir=models_dir,
            confidence_threshold=confidence_threshold,
        )
        self.nutrition_db = load_nutrition_db(nutrition_csv)
        self.benefits_db = load_health_benefits(benefits_json)

    def predict_food(self, image_input: str | Path | Image.Image) -> dict[str, Any]:
        """Run MobileNetV3-Small inference once on the input image."""
        return self.predictor.predict(image_input)

    def analyze_from_prediction(
        self,
        prediction: dict[str, Any],
        portion_size_g: float | None = None,
        user_goal: str = "General healthy eating",
        override_food_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute nutrition and recommendations without re-running model inference."""
        manually_corrected = (
            override_food_id is not None
            and override_food_id != prediction["predicted_class"]
        )
        selected_food_id = override_food_id or prediction["predicted_class"]

        nutrition = calculate_nutrition(
            food_id=selected_food_id,
            portion_size_g=portion_size_g,
            db=self.nutrition_db,
        )
        recs = generate_recommendations(
            nutrition_result=nutrition,
            user_goal=user_goal,
            benefits_db=self.benefits_db,
        )

        est = nutrition["estimated_nutrition"]
        return {
            "predicted_food_name": prediction["predicted_name"],
            "predicted_class": prediction["predicted_class"],
            "confidence": prediction["confidence"],
            "top_3_predictions": prediction["top_3"],
            "low_confidence_warning": prediction["low_confidence_warning"],
            "warning_message": prediction["warning_message"],
            "selected_food_id": selected_food_id,
            "selected_food_name": nutrition["food_name"],
            "manually_corrected": manually_corrected,
            "portion_size_g": nutrition["portion_size_g"],
            "portion_assumed": nutrition["portion_assumed"],
            "portion_note": nutrition["portion_note"],
            "estimated_calories": est["calories"],
            "macronutrients": {
                "protein_g": est["protein_g"],
                "carbohydrates_g": est["carbohydrates_g"],
                "fat_g": est["fat_g"],
            },
            "fiber_g": est["fiber_g"],
            "sugar_g": est["sugar_g"],
            "sodium_mg": est["sodium_mg"],
            "nutrition_per_100g": nutrition["per_100g"],
            "macro_energy_distribution": nutrition["macro_energy_distribution"],
            "health_benefits": recs["health_benefits"],
            "nutritional_concerns": recs["nutritional_concerns"],
            "healthier_preparation": recs["healthier_preparation"],
            "goal_based_recommendations": recs["goal_based_recommendations"],
            "user_goal": recs["user_goal"],
            "nutrition_source": nutrition["nutrition_source"],
            "source_url": nutrition["source_url"],
            "preparation_assumption": nutrition["preparation_assumption"],
            "limitations": LIMITATIONS,
        }

    def run(
        self,
        image_input: str | Path | Image.Image,
        portion_size_g: float | None = None,
        user_goal: str = "General healthy eating",
        override_food_id: str | None = None,
    ) -> dict[str, Any]:
        """Run the full end-to-end pipeline on an image."""
        prediction = self.predict_food(image_input)
        return self.analyze_from_prediction(
            prediction=prediction,
            portion_size_g=portion_size_g,
            user_goal=user_goal,
            override_food_id=override_food_id,
        )


def _print_cli_report(result: dict[str, Any]) -> None:
    """Format and print a readable CLI summary of the pipeline output."""
    print("\n=== NutriVision AI — Food & Nutrition Analysis ===")
    print(f"Predicted Food   : {result['predicted_food_name']} ({result['predicted_class']})")
    print(f"Confidence       : {result['confidence']:.2%}")
    top3_str = ", ".join(
        f"{p['display_name']} ({p['confidence']:.1%})" for p in result["top_3_predictions"]
    )
    print(f"Top-3            : {top3_str}")
    if result["low_confidence_warning"]:
        print(f"WARNING          : {result['warning_message']}")
    if result["manually_corrected"]:
        print(f"Manual Override  : {result['selected_food_name']} ({result['selected_food_id']})")

    print(f"\nPortion          : {result['portion_size_g']}g ({result['portion_note']})")
    macros = result["macronutrients"]
    print(f"Calories         : {result['estimated_calories']} kcal")
    print(
        f"Macros           : Protein {macros['protein_g']}g | "
        f"Carbs {macros['carbohydrates_g']}g | Fat {macros['fat_g']}g"
    )
    print(
        f"Other Nutrients  : Fibre {result['fiber_g']}g | "
        f"Sugar {result['sugar_g']}g | Sodium {result['sodium_mg']}mg"
    )
    dist = result["macro_energy_distribution"]
    print(
        f"Energy Split     : Protein {dist['protein_pct']}% | "
        f"Carbs {dist['carbohydrates_pct']}% | Fat {dist['fat_pct']}%"
    )

    print("\nHealth Benefits:")
    for item in result["health_benefits"]:
        print(f"  - {item}")

    print(f"\nRecommendations ({result['user_goal']}):")
    for rec in result["goal_based_recommendations"]:
        print(f"  - {rec}")

    print(f"\nSource           : {result['nutrition_source']}")
    print(f"Assumption       : {result['preparation_assumption']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NutriVision AI CLI Demonstration")
    parser.add_argument("--image", type=Path, required=True, help="Path to food image")
    parser.add_argument("--portion", type=float, default=None, help="Portion size in grams")
    parser.add_argument(
        "--goal",
        type=str,
        default="General healthy eating",
        choices=SUPPORTED_GOALS,
        help="User dietary goal",
    )
    parser.add_argument(
        "--override",
        type=str,
        default=None,
        help="Optional manual food_id override (e.g., pizza)",
    )
    parser.add_argument("--models-dir", type=Path, default=Path("backend/models"))
    parser.add_argument("--nutrition-csv", type=Path, default=Path("backend/data/nutrition.csv"))
    parser.add_argument("--benefits-json", type=Path, default=Path("backend/data/health_benefits.json"))
    args = parser.parse_args()

    pipeline = NutriVisionPipeline(
        models_dir=args.models_dir,
        nutrition_csv=args.nutrition_csv,
        benefits_json=args.benefits_json,
    )
    result = pipeline.run(
        image_input=args.image,
        portion_size_g=args.portion,
        user_goal=args.goal,
        override_food_id=args.override,
    )
    _print_cli_report(result)


if __name__ == "__main__":
    main()
