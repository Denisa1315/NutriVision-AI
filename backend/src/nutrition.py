"""Nutritional database loading and portion-based calculation engine.

Keeps nutritional math strictly separate from presentation logic:
- Nutrient amount = (portion_size_g * nutrient_per_100g) / 100
- Macronutrient energy: Protein = 4 kcal/g, Carbs = 4 kcal/g, Fat = 9 kcal/g
- Missing nutrient values remain None rather than being fabricated or zeroed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_NUTRITION_CSV = Path("backend/data/nutrition.csv")

REQUIRED_COLUMNS = {
    "food_id",
    "food_name",
    "calories_per_100g",
    "protein_per_100g",
    "carbohydrates_per_100g",
    "fat_per_100g",
    "fiber_per_100g",
    "sugar_per_100g",
    "sodium_mg_per_100g",
    "default_serving_size_g",
    "nutrition_source",
    "source_url",
    "preparation_assumption",
}

NUTRIENT_FIELDS = (
    ("calories", "calories_per_100g"),
    ("protein_g", "protein_per_100g"),
    ("carbohydrates_g", "carbohydrates_per_100g"),
    ("fat_g", "fat_per_100g"),
    ("fiber_g", "fiber_per_100g"),
    ("sugar_g", "sugar_per_100g"),
    ("sodium_mg", "sodium_mg_per_100g"),
)


def load_nutrition_db(csv_path: str | Path = DEFAULT_NUTRITION_CSV) -> pd.DataFrame:
    """Load and validate the nutritional reference CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nutrition database not found: {path}")

    df = pd.read_csv(path)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Nutrition database missing required columns: {sorted(missing_cols)}")

    if df["food_id"].duplicated().any():
        raise ValueError("Nutrition database contains duplicate food_id entries.")

    return df.set_index("food_id", drop=False)


def validate_portion_size(portion_size_g: float) -> float:
    """Validate that a user-entered portion size in grams is positive and realistic."""
    if isinstance(portion_size_g, bool) or not isinstance(portion_size_g, (int, float)):
        raise ValueError("Portion size must be a numeric value in grams.")
    portion = float(portion_size_g)
    if portion <= 0 or portion > 5000:
        raise ValueError("Portion size must be greater than 0g and at most 5000g.")
    return portion


def _safe_float(val: Any) -> float | None:
    """Convert pandas scalar to float, preserving NaN/None as None."""
    if pd.isna(val):
        return None
    return float(val)


def get_food_nutrition(
    food_id: str,
    db: pd.DataFrame | None = None,
    csv_path: str | Path = DEFAULT_NUTRITION_CSV,
) -> dict[str, Any]:
    """Retrieve per-100g nutritional record for a supported food_id."""
    nutrition_df = db if db is not None else load_nutrition_db(csv_path)
    if food_id not in nutrition_df.index:
        supported = ", ".join(nutrition_df.index.tolist())
        raise ValueError(f"Unsupported food category '{food_id}'. Supported: {supported}")

    row = nutrition_df.loc[food_id]
    return {
        "food_id": str(row["food_id"]),
        "food_name": str(row["food_name"]),
        "default_serving_size_g": _safe_float(row["default_serving_size_g"]),
        "per_100g": {
            out_key: _safe_float(row[col_name])
            for out_key, col_name in NUTRIENT_FIELDS
        },
        "nutrition_source": str(row["nutrition_source"]),
        "source_url": str(row["source_url"]),
        "preparation_assumption": str(row["preparation_assumption"]),
    }


def calculate_macro_energy_distribution(
    protein_g: float | None,
    carbs_g: float | None,
    fat_g: float | None,
) -> dict[str, Any]:
    """Compute macronutrient energy (kcal) and percentage breakdown."""
    p_kcal = (protein_g * 4.0) if protein_g is not None else 0.0
    c_kcal = (carbs_g * 4.0) if carbs_g is not None else 0.0
    f_kcal = (fat_g * 9.0) if fat_g is not None else 0.0
    total_macro_kcal = p_kcal + c_kcal + f_kcal

    if total_macro_kcal <= 0:
        return {
            "protein_kcal": 0.0,
            "carbohydrates_kcal": 0.0,
            "fat_kcal": 0.0,
            "protein_pct": 0.0,
            "carbohydrates_pct": 0.0,
            "fat_pct": 0.0,
        }

    return {
        "protein_kcal": round(p_kcal, 1),
        "carbohydrates_kcal": round(c_kcal, 1),
        "fat_kcal": round(f_kcal, 1),
        "protein_pct": round((p_kcal / total_macro_kcal) * 100.0, 1),
        "carbohydrates_pct": round((c_kcal / total_macro_kcal) * 100.0, 1),
        "fat_pct": round((f_kcal / total_macro_kcal) * 100.0, 1),
    }


def calculate_nutrition(
    food_id: str,
    portion_size_g: float | None = None,
    db: pd.DataFrame | None = None,
    csv_path: str | Path = DEFAULT_NUTRITION_CSV,
) -> dict[str, Any]:
    """Calculate scaled nutritional values for a food item and portion size."""
    record = get_food_nutrition(food_id=food_id, db=db, csv_path=csv_path)

    if portion_size_g is None:
        default_g = record["default_serving_size_g"]
        if default_g is None:
            raise ValueError(f"No default serving size available for '{food_id}'.")
        portion_g = float(default_g)
        portion_assumed = True
    else:
        portion_g = validate_portion_size(portion_size_g)
        portion_assumed = False

    scaled: dict[str, float | None] = {}
    for out_key, _ in NUTRIENT_FIELDS:
        per_100 = record["per_100g"][out_key]
        scaled[out_key] = round((portion_g * per_100) / 100.0, 2) if per_100 is not None else None

    macro_energy = calculate_macro_energy_distribution(
        protein_g=scaled["protein_g"],
        carbs_g=scaled["carbohydrates_g"],
        fat_g=scaled["fat_g"],
    )

    return {
        "food_id": record["food_id"],
        "food_name": record["food_name"],
        "portion_size_g": round(portion_g, 1),
        "portion_assumed": portion_assumed,
        "portion_note": (
            f"Assumed default serving size ({portion_g:.0f}g)"
            if portion_assumed
            else f"User-specified portion size ({portion_g:.0f}g)"
        ),
        "estimated_nutrition": scaled,
        "per_100g": record["per_100g"],
        "macro_energy_distribution": macro_energy,
        "nutrition_source": record["nutrition_source"],
        "source_url": record["source_url"],
        "preparation_assumption": record["preparation_assumption"],
        "variability_note": (
            "Nutritional values are reference estimates and vary depending on "
            "ingredients, cooking oil, and preparation methods."
        ),
    }
