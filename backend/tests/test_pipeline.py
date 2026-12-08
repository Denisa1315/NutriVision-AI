"""Integration tests for the end-to-end NutriVisionPipeline."""

from pathlib import Path

from src.pipeline import NutriVisionPipeline


TEST_DATA_DIR = Path("backend/data/food101_subset/test")


def test_end_to_end_pipeline_and_recalculation():
    pipeline = NutriVisionPipeline()
    sample_img = sorted((TEST_DATA_DIR / "grilled_salmon").glob("*.jpg"))[0]

    prediction = pipeline.predict_food(sample_img)
    res_150 = pipeline.analyze_from_prediction(
        prediction=prediction,
        portion_size_g=150,
        user_goal="Muscle gain",
    )
    res_300 = pipeline.analyze_from_prediction(
        prediction=prediction,
        portion_size_g=300,
        user_goal="Fat loss",
    )

    assert res_150["predicted_class"] == res_300["predicted_class"]
    assert res_300["estimated_calories"] == res_150["estimated_calories"] * 2
    assert res_150["user_goal"] == "Muscle gain"
    assert res_300["user_goal"] == "Fat loss"


def test_manual_food_category_override():
    pipeline = NutriVisionPipeline()
    sample_img = sorted((TEST_DATA_DIR / "pizza").glob("*.jpg"))[0]

    result = pipeline.run(
        image_input=sample_img,
        portion_size_g=200,
        user_goal="General healthy eating",
        override_food_id="caesar_salad",
    )
    assert result["selected_food_id"] == "caesar_salad"
    assert result["selected_food_name"] == "Caesar Salad"
