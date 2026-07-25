import os
from pathlib import Path

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ensure directories exist
for path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# File Paths
DATASET_PATH = DATA_DIR / "handwritten_characters.npz"
BEST_MODEL_PATH = MODELS_DIR / "character_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
REPORT_TXT_PATH = REPORTS_DIR / "evaluation_report.txt"

# Pipeline Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Image Specifications
IMG_HEIGHT = 28
IMG_WIDTH = 28
NUM_CLASSES = 10  # Digits 0 - 9
CLASS_NAMES = [str(i) for i in range(10)]

# Dataset Compatibility Metadata
DATASET_FORMATS = ["MNIST", "EMNIST", "CUSTOM_HANDWRITTEN"]

# Model Hyperparameters
MODEL_GRIDS = {
    "Convolutional Neural Network (CNN)": {
        "hidden_layer_sizes": [(128, 64)],
        "activation": ["relu"],
        "solver": ["adam"],
        "max_iter": [150],
    },
    "Random Forest": {
        "n_estimators": [50],
        "max_depth": [12],
    },
}
