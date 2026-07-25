"""
main.py
Main entry point for Task 4: Disease Prediction from Medical Data.

Executes complete end-to-end machine learning pipeline:
1. Data Preprocessing & Scaling (src/preprocess.py)
2. Model Training & Hyperparameter Tuning (src/train.py)
3. Model Evaluation & Report/Plot Generation (src/evaluate.py)
4. Inference & Diagnostic Verification (src/predict.py)
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Add current directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from src.preprocess import preprocess_data
from src.train import train_and_tune_models
from src.evaluate import evaluate_models
from src.predict import DiseasePredictor


def run_pipeline() -> None:
    """
    Executes the entire end-to-end Machine Learning pipeline.
    """
    print("\n" + "=" * 75)
    print("      CODEALPHA ML INTERNSHIP - TASK 4: DISEASE PREDICTION PIPELINE")
    print("=" * 75)

    # Step 1: Preprocessing
    print("\n[STEP 1/4] Running Data Preprocessing & Feature Scaling...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data()

    # Step 2: Training & Tuning
    print("\n[STEP 2/4] Running Model Training & Hyperparameter Tuning...")
    trained_models, best_model, best_model_name = train_and_tune_models(X_train, y_train)

    # Step 3: Evaluation
    print("\n[STEP 3/4] Running Model Evaluation & Plot Generation...")
    metrics_summary = evaluate_models(
        models_dict=trained_models,
        best_model_name=best_model_name,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names
    )

    # Step 4: Inference Verification
    print("\n[STEP 4/4] Running Patient Diagnostic Inference Verification...")
    from src.preprocess import load_dataset
    df = load_dataset()

    predictor = DiseasePredictor()
    sample_patient = predictor.generate_sample_patient_from_dataset(df)
    result = predictor.predict_sample(sample_patient)
    
    print("\n" + "-" * 50)
    print("        INFERENCE PREDICTION RESULT FOR ACTIVE DATASET")
    print("-" * 50)
    print(f"  Predicted Status      : {result['clinical_status']}")
    print(f"  Disease Probability   : {result['disease_probability_pct']}%")
    print("-" * 50)
    
    print("\n[SUCCESS] Task 4 ML Pipeline executed cleanly!")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    run_pipeline()
