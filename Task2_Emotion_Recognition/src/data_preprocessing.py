"""
Data Preprocessing Module for Speech Emotion Recognition
Handles Label Encoding for emotion categories, StandardScaler normalization, and Stratified train-test split.
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

import config

class EmotionDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: List[str] = []

    def fit_transform_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocesses acoustic feature dataframe, encodes emotion target labels, and performs stratified split.
        """
        X = df.drop(columns=[config.TARGET_COL])
        y_raw = df[config.TARGET_COL].values
        self.feature_names = list(X.columns)

        # Fit LabelEncoder on multiclass target emotions
        y_encoded = self.label_encoder.fit_transform(y_raw)

        # Stratified train-test split
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y_encoded
        )

        # Fit StandardScaler strictly on training split
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)

        # Save fitted artifacts
        joblib.dump(self.scaler, config.SCALER_PATH)
        joblib.dump(self.label_encoder, config.ENCODER_PATH)

        print(f"[PREPROCESS] Scaler saved to {config.SCALER_PATH}")
        print(f"[PREPROCESS] LabelEncoder saved to {config.ENCODER_PATH}")
        print(f"Features: {X_train_scaled.shape[1]} acoustic features across {len(self.label_encoder.classes_)} emotion classes.")

        return X_train_scaled, X_test_scaled, y_train, y_test

def load_speech_data(data_path: Path = config.DATASET_PATH) -> pd.DataFrame:
    """Loads acoustic speech emotion dataset CSV."""
    if not data_path.exists():
        from src.feature_extraction import generate_synthetic_speech_dataset
        print(f"[WARN] Dataset missing at {data_path}. Generating acoustic feature dataset...")
        df = generate_synthetic_speech_dataset()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
    return df
