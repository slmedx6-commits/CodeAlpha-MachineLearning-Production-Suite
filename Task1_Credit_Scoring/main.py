"""
Master Execution Entry Point for Task 1: Credit Scoring Model
Runs end-to-end data generation, preprocessing, model tuning, evaluation, and sample inference.
"""

import sys
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.data_preprocessing import load_raw_data, CreditDataPreprocessor
from src.train_model import CreditModelTrainer
from src.evaluate_model import ModelEvaluator
from src.predict import CreditScorer

def main():
    print("==========================================================")
    print(" CODEALPHA TASK 1: FINANCIAL CREDIT SCORING MODEL PIPELINE")
    print("==========================================================")

    # 1. Load Data (Auto-detects any CSV file in data/ folder)
    df = load_raw_data(config.DATA_DIR)
    print(f"[DATA] Dataset Loaded: {df.shape[0]} rows, {df.shape[1]} columns.")

    # 2. Data Preprocessing & Stratified Splitting
    preprocessor = CreditDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform_data(df)

    # 3. Model Training & Cross-Validation Tuning
    trainer = CreditModelTrainer()
    tuning_results = trainer.train_and_tune(X_train, y_train)

    # 4. Multi-Metric Evaluation & Diagnostics
    evaluator = ModelEvaluator(feature_names=preprocessor.feature_names)

    # Evaluate Champion Model
    champion_model = trainer.best_model
    champion_metrics = evaluator.evaluate_model(
        champion_model, X_test, y_test, model_name=trainer.best_model_name
    )

    print("\n[PLOTS] Generating Publication Figure Plots...")
    evaluator.plot_confusion_matrix(
        champion_model, X_test, y_test, save_path=config.PLOTS_DIR / "confusion_matrix.png"
    )
    evaluator.plot_roc_curve(
        {name: res["best_estimator"] for name, res in tuning_results.items()},
        X_test, y_test, save_path=config.PLOTS_DIR / "roc_curve.png"
    )
    evaluator.plot_feature_importance(
        champion_model, save_path=config.PLOTS_DIR / "feature_importance.png"
    )

    evaluator.save_reports(champion_metrics, tuning_results, champion_model, X_test, y_test)

    # 5. Inference Verification for Active Dataset
    print("\n[INFERENCE] Verifying Real-Time Applicant Inference Pipeline...")
    scorer = CreditScorer()
    sample_applicant = scorer.generate_sample_from_dataset(df)
    assessment = scorer.predict_applicant(sample_applicant)

    print(f"  Active Dataset Sample Result: Credit Score {assessment['credit_score']} | Tier: {assessment['risk_tier']} | Default Prob: {assessment['default_probability_pct']}%")
    print("\n[SUCCESS] Task 1 Pipeline Execution Completed Successfully!")

if __name__ == "__main__":
    main()
