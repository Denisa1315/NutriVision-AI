# NutriVision-AI

**NutriVision AI** is an end-to-end AI-powered food recognition and nutritional analysis system built with PyTorch (MobileNetV3-Small), a USDA/IFCT-referenced nutritional calculation engine, a rule-based dietary recommendation engine, and a Streamlit dashboard.

## Problem Statement & Objectives

Tracking daily nutrition manually is tedious, while pure generative AI tools can hallucinate calorie counts. NutriVision AI separates **visual food classification** (CNN) from **deterministic nutritional calculation** (reference database + portion math):

1. Classify a food image into 1 of 10 supported Food-101 categories using transfer learning (`MobileNetV3-Small`).
2. Scale calories, macronutrients, fibre, sugar, and sodium from credible reference data based on a user-specified or default portion size.
3. Provide evidence-based health benefits and explainable, goal-based dietary recommendations.

## System Architecture

```mermaid
flowchart LR
    A["Food Image (JPG/PNG)"] --> B["RGB Preprocessing (224x224)"]
    B --> C["MobileNetV3-Small (PyTorch)"]
    C --> D["Top-3 Predictions + Confidence"]
    D --> E["Optional Manual Override"]
    E --> F["Portion Size (g)"]
    F --> G["Nutrition Database (USDA/IFCT)"]
    G --> H["Scaled Nutrients + 4/4/9 Macro Split"]
    H --> I["Health Benefits + Rule-Based Recommendations"]
```

## Technology Stack

- **ML & Backend:** Python 3.11, PyTorch, Torchvision, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Pillow
- **Frontend:** Streamlit, Plotly
- **Testing:** Pytest (`backend/tests/` + Streamlit `AppTest`)

## Dataset & Model Performance

- **Dataset:** 10-class subset of Food-101 (`caesar_salad`, `french_fries`, `fried_rice`, `grilled_salmon`, `hamburger`, `ice_cream`, `omelette`, `pancakes`, `pizza`, `samosa`)
- **Splits:** 2,400 train / 600 validation / 2,500 held-out official test images
- **Model:** `MobileNetV3-Small` pretrained on ImageNet-1K (8 frozen-backbone epochs + 2 fine-tuning epochs on Apple MPS in 76.4s)
- **Actual Evaluation Metrics (2,500 test images):**
  - Validation Accuracy: **77.50%**
  - Test Accuracy: **79.76%**
  - Macro F1-Score: **0.7980**
  - Macro Precision / Recall: **0.7998** / **0.7976**

> **Note:** Trained model weights (`backend/models/food_model.pth`) and dataset images (`backend/data/food101_subset/`) are excluded from Git via `.gitignore`. Run the training commands below (or `backend/notebooks/training.ipynb` on Google Colab) to regenerate them locally.

## Installation & Execution

```bash
# 1. Create and activate Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install backend & frontend dependencies
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m pip install -r frontend/requirements.txt

# 3. (Optional) Download dataset, train, and evaluate
PYTHONPATH=backend .venv/bin/python -m src.dataset --data-dir backend/data/food101_subset --results-dir backend/results
PYTHONPATH=backend .venv/bin/python -m src.train --data-dir backend/data/food101_subset --models-dir backend/models --results-dir backend/results
PYTHONPATH=backend .venv/bin/python -m src.evaluate --data-dir backend/data/food101_subset --models-dir backend/models --results-dir backend/results

# 4. Run Backend CLI Demonstration
PYTHONPATH=backend .venv/bin/python -m src.pipeline \
  --image backend/data/food101_subset/test/grilled_salmon/grilled_salmon_024500.jpg \
  --portion 180 \
  --goal "Muscle gain"

# 5. Launch Streamlit Frontend
PYTHONPATH=backend .venv/bin/python -m streamlit run frontend/app.py

# 6. Run All Tests
PYTHONPATH=backend .venv/bin/python -m pytest backend/tests -v
```

## Known Limitations & Future Enhancements

- **Limitations:** Recognizes a single dominant food item from 10 supported categories; cannot estimate food weight, hidden ingredients, or cooking oil from an image; softmax confidence does not guarantee out-of-distribution detection.
- **Future Enhancements:** Multi-item food detection, expanded Food-101/Indian food coverage, and optional Grad-CAM visual explanations.
