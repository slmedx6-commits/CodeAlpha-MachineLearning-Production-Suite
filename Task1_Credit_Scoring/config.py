import os
from pathlib import Path

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ensure required directories exist
for path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Data file paths
DATASET_PATH = DATA_DIR / "credit_data.csv"
BEST_MODEL_PATH = MODELS_DIR / "credit_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
REPORT_TXT_PATH = REPORTS_DIR / "evaluation_report.txt"

# Pipeline Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "default_status"

# Credit Scoring Feature Definitions
NUMERICAL_FEATURES = [
    "age",
    "annual_income",
    "debt_to_income_ratio",
    "revolving_utilization",
    "num_open_credit_lines",
    "num_derogatory_reports",
    "num_late_payments_30_59_days",
    "num_late_payments_90_plus_days",
]

CATEGORICAL_FEATURES = [
    "home_ownership",  # RENT, OWN, MORTGAGE
    "loan_intent",      # PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION
]

# Hyperparameter Grids for Model Optimization
MODEL_GRIDS = {
    "Logistic Regression": {
        "C": [0.1, 1.0],
        "solver": ["lbfgs"],
        "max_iter": [500],
    },
    "Decision Tree": {
        "max_depth": [5, 10],
        "min_samples_split": [2, 5],
        "criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "n_estimators": [50],
        "max_depth": [5, 10],
        "class_weight": ["balanced"],
    },
    "Gradient Boosting": {
        "n_estimators": [50],
        "learning_rate": [0.1],
        "max_depth": [3],
    },
}
