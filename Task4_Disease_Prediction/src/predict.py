"""
predict.py
Inference module for Task 4: Disease Prediction from Medical Data.
Loads persisted fitted scaler and candidate model to evaluate patient diagnostic risk.
Supports dynamic patient profile generation for any custom CSV dataset.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Union

import joblib
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

class DiseasePredictor:
    def __init__(self, model_path: Path = config.BEST_MODEL_PATH, scaler_path: Path = config.SCALER_PATH):
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Model or Scaler artifacts missing. Run main.py training pipeline first.")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def generate_sample_patient_from_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generates a realistic patient profile matching the columns of the currently loaded dataset.
        """
        target_col = config.TARGET_COLUMN
        if target_col not in df.columns:
            target_col = df.columns[-1]
        feature_df = df.drop(columns=[target_col], errors="ignore")

        patient = {}
        for col in feature_df.columns:
            if pd.api.types.is_numeric_dtype(feature_df[col]):
                patient[col] = float(feature_df[col].median())
            else:
                patient[col] = str(feature_df[col].mode()[0]) if len(feature_df[col].mode()) > 0 else "0"
        return patient

    def predict_sample(self, patient_data: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """
        Predicts disease probability and clinical status for a given patient profile.
        """
        if isinstance(patient_data, dict):
            df_patient = pd.DataFrame([patient_data])
        else:
            df_patient = patient_data

        # Transform using fitted scaler
        X_scaled = self.scaler.transform(df_patient)

        # Get risk probability
        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba(X_scaled)[0, 1]
        else:
            prob = float(self.model.predict(X_scaled)[0])

        status = "High Risk (Disease Detected)" if prob >= 0.50 else "Low Risk (Healthy / Clear)"

        return {
            "disease_probability_pct": round(prob * 100, 2),
            "clinical_status": status
        }

if __name__ == "__main__":
    from src.preprocess import load_dataset
    try:
        df = load_dataset(config.DATASET_PATH)
        predictor = DiseasePredictor()
        patient = predictor.generate_sample_patient_from_dataset(df)
        res = predictor.predict_sample(patient)
        print("[INFERENCE] Medical Risk Assessment for Active Dataset:")
        print(f"  Status: {res['clinical_status']}")
        print(f"  Disease Probability: {res['disease_probability_pct']}%")
    except Exception as e:
        print(f"[INFERENCE NOTICE] {e}")
