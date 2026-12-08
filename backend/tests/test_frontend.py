"""Frontend integration tests using Streamlit AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.pipeline import NutriVisionPipeline


APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
TEST_IMAGE = Path(__file__).resolve().parents[2] / "backend/data/food101_subset/test/grilled_salmon/grilled_salmon_024500.jpg"


def test_app_boots_with_three_tabs():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3


def test_app_displays_model_performance_metrics():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "79.76%" in metric_values
    assert "0.7980" in metric_values
