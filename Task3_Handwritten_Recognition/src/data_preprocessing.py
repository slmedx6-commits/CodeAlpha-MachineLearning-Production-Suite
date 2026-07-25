"""
Data Preprocessing Module for Handwritten Character Recognition
Flattens 28x28 image matrices to 784 pixel vectors, normalizes values, and performs stratified split.
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config

class CharacterDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform_data(self, X_img: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocesses 28x28 image array (N, 28, 28) into flattened scaled pixel vectors (N, 784).
        """
        num_samples = X_img.shape[0]
        X_flat = X_img.reshape(num_samples, -1)

        # Stratified Train-Test Split
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_flat, y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y
        )

        # Fit StandardScaler on pixel intensities
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)

        # Save fitted scaler
        joblib.dump(self.scaler, config.SCALER_PATH)
        print(f"[PREPROCESS] Pixel intensity Scaler saved to {config.SCALER_PATH}")
        print(f"Data shape: Train {X_train_scaled.shape}, Test {X_test_scaled.shape} across {len(np.unique(y))} classes.")

        return X_train_scaled, X_test_scaled, y_train, y_test

def load_character_data(data_path: Path = config.DATASET_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Loads 28x28 character dataset .npz file."""
    if not data_path.exists():
        from data.generate_character_dataset import generate_handwritten_dataset
        print(f"[WARN] Dataset missing at {data_path}. Generating synthetic handwritten digit dataset...")
        X, y = generate_handwritten_dataset(num_samples=1500)
        np.savez_compressed(data_path, images=X, labels=y)
    else:
        data = np.load(data_path)
        X, y = data["images"], data["labels"]
    return X, y
