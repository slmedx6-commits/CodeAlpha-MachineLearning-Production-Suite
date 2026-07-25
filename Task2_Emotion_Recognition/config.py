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
DATASET_PATH = DATA_DIR / "speech_emotion_features.csv"
BEST_MODEL_PATH = MODELS_DIR / "emotion_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
REPORT_TXT_PATH = REPORTS_DIR / "evaluation_report.txt"

# Pipeline Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "emotion"

# Target Emotions
EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

# Audio Signal Feature Extraction Specifications
SAMPLE_RATE = 22050
DURATION = 2.5  # seconds
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512

# Dataset Compatibility Metadata
DATASET_FORMATS = ["RAVDESS", "TESS", "EMO-DB", "CUSTOM_AUDIO"]

# Model Training Grids
MODEL_GRIDS = {
    "1D-CNN Deep Neural Network": {
        "hidden_layer_sizes": [(64, 32)],
        "activation": ["relu"],
        "solver": ["adam"],
        "max_iter": [150],
    },
    "Random Forest": {
        "n_estimators": [50],
        "max_depth": [10],
    },
}
