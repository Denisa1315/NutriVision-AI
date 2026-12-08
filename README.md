# NutriVision-AI

NutriVision AI is a deep learning-powered food recognition and nutritional analysis system.

> **Phase 1 (Current):** Dataset preparation, MobileNetV3-Small transfer learning, and evaluation pipeline (`backend/`). The `frontend/` directory is reserved as a placeholder for the upcoming UI phase.

## Project Structure

```text
NutriVision-AI/
├── backend/
│   ├── data/                  # Downloaded 10-class Food-101 subset (gitignored)
│   ├── models/                # Saved weights (.pth, gitignored) + class_names.json & model_config.json
│   ├── notebooks/
│   │   └── training.ipynb     # Google Colab-compatible training & evaluation notebook
│   ├── results/               # Plots and evaluation metrics (metrics.json, confusion_matrix.png, etc.)
│   ├── src/
│   │   ├── __init__.py
│   │   ├── dataset.py         # Efficient 10-class Food-101 download, splits, transforms, visualizations
│   │   ├── model.py           # MobileNetV3-Small transfer learning & device detection (CUDA/MPS/CPU)
│   │   ├── train.py           # Training loop, early stopping, fine-tuning, model/config export
│   │   └── evaluate.py        # Held-out test evaluation, classification report, confusion matrix
│   └── requirements.txt
├── frontend/                  # Placeholder for future frontend application
├── .gitignore
├── LICENSE
└── README.md
```

## Target Food-101 Categories (10 Classes)

Pizza, Hamburger, French fries, Fried rice, Omelette, Pancakes, Ice cream, Samosa, Caesar salad, and Grilled salmon.

- **Train / Val split:** 300 images/class from the official Food-101 `train` split, stratified 80%/20% into **240 train** and **60 val** per class (2,400 train / 600 val).
- **Test split:** All **250 images/class** from the official Food-101 `test` split (2,500 test images, zero data leakage).

## Setup & Execution

```bash
# 1. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install backend dependencies
pip install -r backend/requirements.txt

# 3. Prepare dataset, splits, and exploratory visualizations
PYTHONPATH=backend python -m src.dataset --data-dir backend/data/food101_subset --results-dir backend/results

# 4. Train MobileNetV3-Small (8 frozen-backbone epochs + 2 fine-tuning epochs)
PYTHONPATH=backend python -m src.train --data-dir backend/data/food101_subset --models-dir backend/models --results-dir backend/results

# 5. Evaluate on the held-out test set
PYTHONPATH=backend python -m src.evaluate --data-dir backend/data/food101_subset --models-dir backend/models --results-dir backend/results
```

For GPU training in Google Colab, open `backend/notebooks/training.ipynb`.

## Phase 1 Results (MobileNetV3-Small on Apple MPS)

- **Best Validation Accuracy:** `0.7750` (77.50%)
- **Test Accuracy:** `0.7976` (79.76% on 2,500 held-out images)
- **Macro F1-Score:** `0.7980`
- **Macro Precision / Recall:** `0.7998` / `0.7976`
