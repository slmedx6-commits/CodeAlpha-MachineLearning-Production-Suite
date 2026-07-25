"""
Inference & Prediction Module for Credit Scoring Model
Transforms raw applicant profiles, predicts default risk probabilities,
and assigns credit scores & decision recommendations.
Supports dynamic feature matching for any custom CSV dataset.
"""

import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Union
from pathlib import Path

import config

class CreditScorer:
    def __init__(self, model_path=config.BEST_MODEL_PATH, scaler_path=config.SCALER_PATH):
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Model or Scaler artifacts missing. Run pipeline training first.")

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(scaler_path)

    def calculate_credit_rating(self, default_prob: float) -> int:
        """
        Converts default probability into a 300 - 850 Credit Score rating scale.
        """
        score = int(850 - (default_prob * 550))
        return max(300, min(850, score))

    def get_risk_tier(self, score: int) -> Tuple[str, str]:
        """Maps credit score to risk tier and underwriting recommendation."""
        if score >= 740:
            return "Low Risk (Excellent)", "Approve (Standard Rate)"
        elif score >= 670:
            return "Low-Moderate Risk (Good)", "Approve (Standard Rate)"
        elif score >= 580:
            return "Moderate Risk (Fair)", "Manual Underwriting Review"
        else:
            return "High Risk (Poor)", "Decline Loan Application"

    def generate_sample_from_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generates a realistic applicant profile dynamically matching the columns of the given dataset.
        """
        target_col = getattr(self.preprocessor, "target_col", config.TARGET_COL)
        feature_df = df.drop(columns=[target_col], errors="ignore")
        
        sample = {}
        for col in feature_df.columns:
            if pd.api.types.is_numeric_dtype(feature_df[col]):
                sample[col] = float(feature_df[col].median())
            else:
                sample[col] = str(feature_df[col].mode()[0]) if len(feature_df[col].mode()) > 0 else "Unknown"
        return sample

    def predict_applicant(self, applicant_data: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """
        Predicts credit risk score and decision recommendation for a given applicant.
        """
        if isinstance(applicant_data, dict):
            df = pd.DataFrame([applicant_data])
        else:
            df = applicant_data

        # Transform raw features through fitted pipeline
        X_scaled = self.preprocessor.transform(df)

        # Compute default probability
        if hasattr(self.model, "predict_proba"):
            default_prob = self.model.predict_proba(X_scaled)[0, 1]
        else:
            default_prob = float(self.model.predict(X_scaled)[0])

        credit_score = self.calculate_credit_rating(default_prob)
        risk_tier, recommendation = self.get_risk_tier(credit_score)

        return {
            "default_probability_pct": round(default_prob * 100, 2),
            "credit_score": credit_score,
            "risk_tier": risk_tier,
            "recommendation": recommendation,
        }

if __name__ == "__main__":
    from src.data_preprocessing import load_raw_data
    df = load_raw_data(config.DATA_DIR)
    
    try:
        scorer = CreditScorer()
        sample_applicant = scorer.generate_sample_from_dataset(df)
        result = scorer.predict_applicant(sample_applicant)
        print("[INFERENCE] Credit Risk Assessment for Active Dataset:")
        for k, v in result.items():
            print(f"  {k}: {v}")
    except Exception as e:
        print(f"[INFERENCE NOTICE] {e}")
