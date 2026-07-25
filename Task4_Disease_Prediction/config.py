"""
config.py
Central Configuration file for Task 4: Disease Prediction from Medical Data.
Defines directory paths, hyperparameters, feature definitions, and random seeds.
"""

from pathlib import Path

# Base Directory Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# File Paths
DATASET_PATH = DATA_DIR / "heart.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
REPORT_TXT_PATH = REPORTS_DIR / "evaluation_report.txt"

# Ensure required directories exist
for path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Data Preprocessing Configurations
RANDOM_STATE = 42
TEST_SIZE = 0.2
DEDUPLICATE = True

# Feature Definitions
TARGET_COLUMN = "target"
NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

# Dataset Compatibility Metadata (UCI ML Repository)
UCI_DATASETS = ["Heart Disease", "Diabetes", "Breast Cancer", "Custom Medical"]

# Model Hyperparameters Grid for Tuning
HYPERPARAMETER_GRIDS = {
    "LogisticRegression": {
        "C": [0.1, 1.0],
        "solver": ["lbfgs"],
        "max_iter": [500]
    },
    "RandomForest": {
        "n_estimators": [50],
        "max_depth": [5, 10],
        "random_state": [RANDOM_STATE]
    },
    "SupportVectorMachine": {
        "C": [1.0],
        "kernel": ["rbf"],
        "probability": [True]
    },
    "XGBoost_Classifier": {
        "n_estimators": [50],
        "learning_rate": [0.1],
        "max_depth": [3]
    },
    "KNearestNeighbors": {
        "n_neighbors": [5],
        "weights": ["uniform"]
    }
}
