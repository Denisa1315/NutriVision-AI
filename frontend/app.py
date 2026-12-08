"""NutriVision AI — Streamlit Frontend Application."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure backend/src is importable regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.pipeline import NutriVisionPipeline  # noqa: E402
from src.recommendations import SUPPORTED_GOALS  # noqa: E402


MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "data"
RESULTS_DIR = BACKEND_DIR / "results"
STYLES_PATH = Path(__file__).resolve().parent / "styles.css"


st.set_page_config(
    page_title="NutriVision AI",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _load_css() -> None:
    if STYLES_PATH.is_file():
        st.markdown(f"<style>{STYLES_PATH.read_text()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading MobileNetV3-Small model and nutritional databases...")
def load_pipeline() -> NutriVisionPipeline:
    """Load and cache the backend pipeline once per Streamlit server process."""
    return NutriVisionPipeline(
        models_dir=MODELS_DIR,
        nutrition_csv=DATA_DIR / "nutrition.csv",
        benefits_json=DATA_DIR / "health_benefits.json",
    )


def _fmt_nutrient(value: float | None, unit: str = "g") -> str:
    """Display 'Not available' instead of zero when a nutrient value is missing."""
    if value is None:
        return "Not available"
    if unit == "kcal":
        return f"{value:.0f} kcal"
    if unit == "mg":
        return f"{value:.0f} mg"
    return f"{value:.1f} {unit}"


def _sync_portion_from_slider() -> None:
    st.session_state["portion_g"] = float(st.session_state["portion_slider"])
    st.session_state["portion_input"] = float(st.session_state["portion_slider"])


def _sync_portion_from_input() -> None:
    st.session_state["portion_g"] = float(st.session_state["portion_input"])
    st.session_state["portion_slider"] = float(st.session_state["portion_input"])


def _render_header() -> None:
    st.markdown(
        """
        <div class="nv-header">
            <h1 class="nv-title">NutriVision AI</h1>
            <p class="nv-subtitle">AI-Powered Food Recognition and Nutritional Analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_food_analyzer(pipeline: NutriVisionPipeline) -> None:
    class_meta = pipeline.predictor.class_meta
    classes: list[str] = class_meta["classes"]
    display_names: dict[str, str] = class_meta["display_names"]

    st.info(
        "Upload a clear photo containing a **single dominant food item** from the 10 supported "
        "categories: " + ", ".join(display_names[c] for c in classes) + "."
    )

    col_upload, col_results = st.columns([1, 1.35], gap="large")

    with col_upload:
        st.subheader("1. Upload Food Image")
        uploaded_file = st.file_uploader(
            "Choose a food image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Drag and drop or browse for a food image.",
        )

        if uploaded_file is None:
            st.session_state.pop("prediction", None)
            st.session_state.pop("uploaded_file_sig", None)
            st.markdown(
                '<div class="nv-card">Upload an image on the left and click <b>Analyze Food</b> '
                "to run MobileNetV3-Small recognition and nutritional analysis.</div>",
                unsafe_allow_html=True,
            )
            return

        file_sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("uploaded_file_sig") != file_sig:
            st.session_state["uploaded_file_sig"] = file_sig
            st.session_state.pop("prediction", None)
            st.session_state.pop("override_food_id", None)
            st.session_state.pop("portion_g", None)

        try:
            pil_image = Image.open(uploaded_file)
            pil_image.load()
            rgb_image = pil_image.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"Invalid or corrupted image file: {exc}")
            return

        st.image(rgb_image, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)

        if st.button("Analyze Food", type="primary", use_container_width=True):
            with st.spinner("Running MobileNetV3-Small inference..."):
                try:
                    prediction = pipeline.predict_food(rgb_image)
                    st.session_state["prediction"] = prediction
                    st.session_state["override_food_id"] = prediction["predicted_class"]
                    default_g = float(
                        pipeline.nutrition_db.loc[prediction["predicted_class"], "default_serving_size_g"]
                    )
                    st.session_state["portion_g"] = default_g
                    st.session_state["portion_slider"] = default_g
                    st.session_state["portion_input"] = default_g
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")
                    return

    with col_results:
        prediction = st.session_state.get("prediction")
        if prediction is None:
            st.subheader("2. Recognition & Nutrition")
            st.markdown(
                '<div class="nv-card">Click <b>Analyze Food</b> to classify the image and '
                "view nutritional breakdown, health benefits, and recommendations.</div>",
                unsafe_allow_html=True,
            )
            return

        st.subheader("2. Food Recognition Results")

        # Manual food category correction dropdown (does not re-run CNN).
        selected_food_id = st.selectbox(
            "Food Category (AI-predicted by default; change to correct)",
            options=classes,
            format_func=lambda c: display_names.get(c, c),
            key="override_food_id",
        )

        is_corrected = selected_food_id != prediction["predicted_class"]
        if is_corrected:
            st.markdown(
                f'<span class="nv-badge-manual">User-Corrected: {display_names[selected_food_id]}</span> '
                f'(AI predicted: {prediction["predicted_name"]} at {prediction["confidence"]:.1%})',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<span class="nv-badge-ai">AI-Predicted: {prediction["predicted_name"]} '
                f'({prediction["confidence"]:.1%} confidence)</span>',
                unsafe_allow_html=True,
            )

        if prediction["low_confidence_warning"]:
            st.warning(prediction["warning_message"])

        st.caption(
            "Note: The model recognizes only its 10 supported food categories and may "
            "misclassify unsupported foods even with high softmax confidence."
        )

        # Top-3 horizontal probability bars
        top3_df = pd.DataFrame(prediction["top_3"])
        top3_df["confidence_pct"] = top3_df["confidence"] * 100.0
        fig_top3 = px.bar(
            top3_df.iloc[::-1],
            x="confidence_pct",
            y="display_name",
            orientation="h",
            text=top3_df.iloc[::-1]["confidence_pct"].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=["#2E7D32"],
            labels={"confidence_pct": "Confidence (%)", "display_name": ""},
        )
        fig_top3.update_layout(
            height=170,
            margin=dict(l=0, r=10, t=10, b=10),
            xaxis=dict(range=[0, 105]),
            showlegend=False,
        )
        st.plotly_chart(fig_top3, use_container_width=True)

        # Portion size controls (no CNN re-run)
        st.subheader("3. Portion Size Controls")
        default_serving = float(
            pipeline.nutrition_db.loc[selected_food_id, "default_serving_size_g"]
        )
        if "portion_g" not in st.session_state:
            st.session_state["portion_g"] = default_serving
            st.session_state["portion_slider"] = default_serving
            st.session_state["portion_input"] = default_serving

        p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
        with p_col1:
            st.slider(
                "Portion size (grams)",
                min_value=10.0,
                max_value=1000.0,
                step=5.0,
                key="portion_slider",
                on_change=_sync_portion_from_slider,
            )
        with p_col2:
            st.number_input(
                "Exact (g)",
                min_value=1.0,
                max_value=5000.0,
                step=5.0,
                key="portion_input",
                on_change=_sync_portion_from_input,
            )
        with p_col3:
            st.write("")
            st.write("")
            if st.button("Reset Default", use_container_width=True):
                st.session_state["portion_g"] = default_serving
                st.session_state["portion_slider"] = default_serving
                st.session_state["portion_input"] = default_serving
                st.rerun()

        st.warning(
            "Portion size is estimated from a default serving or entered manually. "
            "The AI model does not measure food weight from the image."
        )

        user_goal = st.selectbox("Dietary Goal", options=list(SUPPORTED_GOALS), key="user_goal")

    # Compute nutrition & recommendations without re-running CNN
    portion_val = float(st.session_state.get("portion_g", default_serving))
    portion_arg = None if abs(portion_val - default_serving) < 1e-6 else portion_val

    try:
        analysis = pipeline.analyze_from_prediction(
            prediction=prediction,
            portion_size_g=portion_arg,
            user_goal=user_goal,
            override_food_id=selected_food_id,
        )
    except ValueError as exc:
        st.error(f"Invalid input: {exc}")
        return

    st.divider()
    st.subheader(f"Nutritional Dashboard — {analysis['selected_food_name']} ({analysis['portion_size_g']:.0f}g)")
    st.caption(analysis["portion_note"])

    # Primary calories + 6 nutrient cards
    macros = analysis["macronutrients"]
    m0, m1, m2, m3 = st.columns(4)
    m0.metric("Estimated Calories", _fmt_nutrient(analysis["estimated_calories"], "kcal"))
    m1.metric("Protein", _fmt_nutrient(macros["protein_g"], "g"))
    m2.metric("Carbohydrates", _fmt_nutrient(macros["carbohydrates_g"], "g"))
    m3.metric("Fat", _fmt_nutrient(macros["fat_g"], "g"))

    m4, m5, m6, _ = st.columns(4)
    m4.metric("Fibre", _fmt_nutrient(analysis["fiber_g"], "g"))
    m5.metric("Sugar", _fmt_nutrient(analysis["sugar_g"], "g"))
    m6.metric("Sodium", _fmt_nutrient(analysis["sodium_mg"], "mg"))

    chart_col, table_col = st.columns([1, 1.2], gap="large")
    with chart_col:
        dist = analysis["macro_energy_distribution"]
        total_macro_kcal = dist["protein_kcal"] + dist["carbohydrates_kcal"] + dist["fat_kcal"]
        if total_macro_kcal > 0:
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Protein", "Carbohydrates", "Fat"],
                        values=[dist["protein_kcal"], dist["carbohydrates_kcal"], dist["fat_kcal"]],
                        hole=0.55,
                        marker_colors=["#2E7D32", "#66BB6A", "#A5D6A7"],
                        textinfo="label+percent",
                    )
                ]
            )
            fig_donut.update_layout(
                title="Macronutrient Energy Distribution",
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_donut, use_container_width=True)
            st.caption(
                "Calculated using 4 kcal/g (protein), 4 kcal/g (carbohydrates), and 9 kcal/g (fat). "
                "This may differ slightly from the reference calorie total due to fibre and rounding."
            )
        else:
            st.info("Macronutrient energy distribution cannot be calculated for this entry.")

    with table_col:
        per100 = analysis["nutrition_per_100g"]
        comp_rows = [
            ("Calories (kcal)", per100["calories"], analysis["estimated_calories"], "kcal"),
            ("Protein (g)", per100["protein_g"], macros["protein_g"], "g"),
            ("Carbohydrates (g)", per100["carbohydrates_g"], macros["carbohydrates_g"], "g"),
            ("Fat (g)", per100["fat_g"], macros["fat_g"], "g"),
            ("Fibre (g)", per100["fiber_g"], analysis["fiber_g"], "g"),
            ("Sugar (g)", per100["sugar_g"], analysis["sugar_g"], "g"),
            ("Sodium (mg)", per100["sodium_mg"], analysis["sodium_mg"], "mg"),
        ]
        comp_df = pd.DataFrame(
            [
                {
                    "Nutrient": name,
                    "Per 100g": _fmt_nutrient(v100, unit),
                    f"Selected ({analysis['portion_size_g']:.0f}g)": _fmt_nutrient(vport, unit),
                }
                for name, v100, vport, unit in comp_rows
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.caption(f"**Source:** {analysis['nutrition_source']} ({analysis['source_url']})")
        st.caption(f"**Preparation assumption:** {analysis['preparation_assumption']}")

    st.divider()
    st.subheader("Health Benefits & Rule-Based Recommendations")
    b_col1, b_col2 = st.columns(2, gap="large")
    with b_col1:
        st.markdown("**Health Benefits**")
        for item in analysis["health_benefits"]:
            st.markdown(f"- {item}")

        st.markdown("**Nutritional Concerns**")
        for item in analysis["nutritional_concerns"]:
            st.markdown(f"- {item}")

    with b_col2:
        st.markdown(f"**Recommendations ({analysis['user_goal']})**")
        for rec in analysis["goal_based_recommendations"]:
            st.markdown(f"- {rec}")

        st.markdown("**Healthier Preparation Suggestions**")
        for tip in analysis["healthier_preparation"]:
            st.markdown(f"- {tip}")

    st.caption(
        "Disclaimer: Nutritional estimates and rule-based recommendations are for educational "
        "purposes only and do not constitute medical or individualized clinical nutrition advice."
    )


def _render_model_performance() -> None:
    st.subheader("Model Performance & Evaluation")
    metrics_path = RESULTS_DIR / "metrics.json"
    config_path = MODELS_DIR / "model_config.json"

    if not metrics_path.is_file() or not config_path.is_file():
        st.warning("Evaluation metrics or model configuration files are not available.")
        return

    metrics = json.loads(metrics_path.read_text())
    config = json.loads(config_path.read_text())
    train_cfg = config.get("training", {})

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Val Accuracy", f"{train_cfg.get('best_val_accuracy', 0):.2%}")
    c3.metric("Macro F1-Score", f"{metrics['macro_f1']:.4f}")
    c4.metric("Macro Precision", f"{metrics['macro_precision']:.4f}")
    c5.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")

    st.caption(
        f"Architecture: **MobileNetV3-Small** | Device: **{train_cfg.get('device', 'N/A')}** | "
        f"Training Time: **{train_cfg.get('training_time_seconds', 'N/A')}s** | "
        f"Classes: **{config.get('num_classes', 10)}** | "
        f"Split: **2,400 train / 600 val / {metrics.get('test_samples', 2500)} test**"
    )

    artifacts = [
        ("Training & Validation Curves", RESULTS_DIR / "training_curves.png"),
        ("Test Set Confusion Matrix", RESULTS_DIR / "confusion_matrix.png"),
        ("Sample Test Predictions", RESULTS_DIR / "sample_predictions.png"),
        ("Dataset Class Distribution", RESULTS_DIR / "class_distribution.png"),
        ("Dataset Sample Images", RESULTS_DIR / "sample_images.png"),
    ]
    for title, img_path in artifacts:
        st.markdown(f"#### {title}")
        if img_path.is_file():
            st.image(str(img_path), use_container_width=True)
        else:
            st.info(f"Artifact not found: {img_path.name}")

    with st.expander("ML Concepts & Training Methodology"):
        st.markdown(
            """
            - **MobileNetV3-Small:** Lightweight CNN using inverted residual blocks, depthwise separable convolutions, Squeeze-and-Excitation attention, and Hard-Swish activations.
            - **Transfer Learning & Frozen Backbone:** Pretrained ImageNet-1K feature layers were frozen initially while training a new 10-class linear head.
            - **Fine-Tuning:** The final feature block was unfrozen for 2 epochs at a lower learning rate (`1e-4`) to adapt high-level features to food photography.
            - **Data Augmentation:** Training-only random resized cropping, horizontal flips, rotation, and color jitter.
            - **Cross-Entropy Loss & Adam Optimizer:** Standard multi-class objective optimized with adaptive learning rates.
            - **Evaluation Metrics:** Accuracy, Precision, Recall, Macro F1-score, and Confusion Matrix on 2,500 held-out test images.
            """
        )


def _render_about() -> None:
    st.subheader("About NutriVision AI")
    st.markdown(
        """
        **NutriVision AI** is an end-to-end food recognition and nutritional analysis system built
        as an academic AIML project.

        ### System Workflow
        `Food Image → RGB Preprocessing (224×224) → MobileNetV3-Small → Food Prediction → Portion Size → Nutritional Database → Nutrient Scaling → Health Benefits → Rule-Based Recommendations`

        - **ML Component:** MobileNetV3-Small classifies the dominant food item into one of 10 supported Food-101 categories.
        - **Deterministic Engine:** Nutritional scaling, macronutrient energy distribution (`4/4/9 kcal/g`), and goal-based recommendations are computed deterministically from curated USDA FoodData Central / IFCT reference data.

        ### Known Limitations
        - Recognizes only a single dominant food item from 10 supported categories.
        - Cannot measure food weight, hidden ingredients, or cooking oil from an image.
        - Softmax confidence does not guarantee correctness on out-of-distribution images.
        """
    )


def main() -> None:
    _load_css()
    _render_header()

    try:
        pipeline = load_pipeline()
    except FileNotFoundError as exc:
        st.error(
            f"Backend model or data file missing: {exc}. "
            "Please ensure Phase 1 training and Phase 2 data files are present."
        )
        return
    except Exception as exc:
        st.error(f"Failed to initialize NutriVision AI backend: {exc}")
        return

    tab_analyzer, tab_perf, tab_about = st.tabs(
        ["Food Analyzer", "Model Performance", "About NutriVision"]
    )
    with tab_analyzer:
        _render_food_analyzer(pipeline)
    with tab_perf:
        _render_model_performance()
    with tab_about:
        _render_about()


if __name__ == "__main__":
    main()
