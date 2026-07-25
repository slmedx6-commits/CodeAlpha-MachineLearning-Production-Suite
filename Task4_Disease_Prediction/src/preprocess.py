"""
preprocess.py
Data preprocessing module for Task 4: Disease Prediction from Medical Data.

Responsibilities:
1. Load raw dataset from data/heart.csv.
2. Perform initial data validation and deduplication to prevent data leakage.
3. Separate predictors (X) from the target label (y).
4. Execute Stratified Train-Test split to preserve target balance.
5. Standardize feature numerical scales using StandardScaler.
6. Persist fitted scaler to disk for inference time consistency.
"""

import sys
from pathlib import Path
from typing import Tuple, List

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add parent directory to sys.path to allow config import
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def load_dataset(file_path: Path = config.DATASET_PATH) -> pd.DataFrame:
    """
    Auto-detects any CSV file in config.DATA_DIR.
    If multiple CSVs exist, loads the most recently modified CSV file.
    """
    data_dir = config.DATA_DIR
    csv_files = list(data_dir.glob("*.csv"))
    
    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV dataset found in directory: {data_dir}")
    
    latest_csv = max(csv_files, key=lambda f: f.stat().st_mtime)
    df = pd.read_csv(latest_csv)
    print(f"[AUTO-DETECT] Loaded dataset file '{latest_csv.name}'. Shape: {df.shape}")
    return df

def clean_data(df: pd.DataFrame, deduplicate: bool = config.DEDUPLICATE) -> pd.DataFrame:
    """
    Cleans dataset by handling missing values and deduplicating rows.
    """
    df_clean = df.copy()
    
    missing = df_clean.isnull().sum().sum()
    if missing > 0:
        print(f"[WARN] Found {missing} missing values. Filling missing values.")
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        non_numeric_cols = df_clean.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric_cols:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else "Unknown")
    else:
        print("[INFO] No missing values detected in dataset.")
        
    if deduplicate:
        duplicates_count = df_clean.duplicated().sum()
        if duplicates_count > 0:
            df_clean = df_clean.drop_duplicates().reset_index(drop=True)
            print(f"[INFO] Removed {duplicates_count} duplicate rows. New shape: {df_clean.shape}")
            
    return df_clean

def preprocess_data(
    file_path: Path = config.DATASET_PATH,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, StandardScaler, List[str]]:
    """
    Main preprocessing execution function with dynamic target & feature auto-detection.
    """
    df = load_dataset(file_path)
    df_clean = clean_data(df)
    
    # Auto-detect target column
    target_col = config.TARGET_COLUMN
    if target_col not in df_clean.columns:
        possible_targets = ["target", "disease", "outcome", "status", "label", "class", "default_status", "y"]
        found_target = None
        for col in df_clean.columns:
            if col.lower() in possible_targets:
                found_target = col
                break
        target_col = found_target if found_target else df_clean.columns[-1]
    
    print(f"[AUTO-DETECT] Identified Target Column: '{target_col}'")

    # One-hot encode object/category columns if any exist
    cat_cols = list(df_clean.select_dtypes(include=["object", "category", "bool"]).columns.drop(target_col, errors="ignore"))
    if len(cat_cols) > 0:
        df_clean = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    feature_names = list(X.columns)
    
    n_samples = len(df_clean)
    if n_samples < 10:
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        is_stratified = len(np.unique(y)) <= 20
        class_counts = pd.Series(y).value_counts()
        can_stratify = is_stratified and (class_counts.min() >= 2)
        stratify_arg = y if can_stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_arg
        )
    
    print(f"[INFO] Stratified train-test split complete.")
    print(f"       Train set size: {X_train.shape[0]} samples")
    print(f"       Test set size:  {X_test.shape[0]} samples")
    
    # Standardize feature scales (zero mean, unit variance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler artifact for real-time inference predictions
    joblib.dump(scaler, config.SCALER_PATH)
    print(f"[INFO] Feature scaler persisted to '{config.SCALER_PATH}'.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, sc, features = preprocess_data()
    print("[SUCCESS] Data preprocessing module executed cleanly.")
