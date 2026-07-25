"""
Data Preprocessing Module for Credit Scoring Model
Includes dynamic auto-detection for user-provided CSV datasets,
target column identification, numerical/categorical column inference, and scaling.
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import config

class CreditDataPreprocessor:
    def __init__(self):
        self.config = config
        self.preprocessor = None
        self.feature_names: List[str] = []
        self.numerical_features: List[str] = []
        self.categorical_features: List[str] = []
        self.target_col: str = ""

    def auto_detect_schema(self, df: pd.DataFrame) -> Tuple[str, List[str], List[str]]:
        """
        Dynamically auto-detects target column and infers numerical vs categorical feature types.
        """
        # 1. Detect target column
        possible_targets = ["default_status", "target", "default", "label", "class", "outcome", "status", "y", "is_default"]
        target_col = None

        for col in df.columns:
            if col.lower() in possible_targets:
                target_col = col
                break

        if target_col is None:
            # Fallback to the last column
            target_col = df.columns[-1]

        self.target_col = target_col

        # 2. Infer feature types
        feature_df = df.drop(columns=[target_col])
        self.numerical_features = list(feature_df.select_dtypes(include=[np.number]).columns)
        self.categorical_features = list(feature_df.select_dtypes(include=["object", "category", "bool"]).columns)

        print(f"[AUTO-DETECT] Selected Target Column: '{self.target_col}'")
        print(f"[AUTO-DETECT] Features Inferred: {len(self.numerical_features)} Numerical, {len(self.categorical_features)} Categorical")

        return self.target_col, self.numerical_features, self.categorical_features

    def build_pipeline(self) -> ColumnTransformer:
        """
        Builds dynamic ColumnTransformer for numerical and categorical features.
        """
        transformers = []

        if len(self.numerical_features) > 0:
            num_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])
            transformers.append(("num", num_transformer, self.numerical_features))

        if len(self.categorical_features) > 0:
            cat_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ])
            transformers.append(("cat", cat_transformer, self.categorical_features))

        return ColumnTransformer(transformers=transformers)

    def fit_transform_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocesses raw dataframe, auto-detects schema, performs stratified split, and fits pipeline.
        """
        target_col, num_cols, cat_cols = self.auto_detect_schema(df)
        X = df.drop(columns=[target_col])
        y = df[target_col].values

        n_samples = len(df)
        if n_samples < 10:
            X_train_raw, X_test_raw, y_train, y_test = X, X, y, y
        else:
            is_classification = len(np.unique(y)) <= 20
            class_counts = pd.Series(y).value_counts()
            can_stratify = is_classification and (class_counts.min() >= 2)
            stratify_arg = y if can_stratify else None

            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X, y,
                test_size=config.TEST_SIZE,
                random_state=config.RANDOM_STATE,
                stratify=stratify_arg
            )

        self.preprocessor = self.build_pipeline()
        X_train_scaled = self.preprocessor.fit_transform(X_train_raw)
        X_test_scaled = self.preprocessor.transform(X_test_raw)

        # Extract feature names
        feature_names = list(num_cols)
        if len(cat_cols) > 0:
            cat_onehot_cols = list(
                self.preprocessor.named_transformers_["cat"]
                .named_steps["onehot"]
                .get_feature_names_out(cat_cols)
            )
            feature_names.extend(cat_onehot_cols)

        self.feature_names = feature_names

        # Save fitted preprocessor pipeline
        joblib.dump(self.preprocessor, config.SCALER_PATH)
        print(f"[PREPROCESS] Preprocessor fitted & saved to {config.SCALER_PATH}")
        print(f"Transformed features total: {len(self.feature_names)}")

        return X_train_scaled, X_test_scaled, y_train, y_test

def load_raw_data(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """
    Auto-detects any CSV dataset placed in data_dir.
    If multiple CSVs exist, loads the most recently modified CSV file.
    If no CSV exists, generates default synthetic dataset.
    """
    csv_files = list(data_dir.glob("*.csv"))

    if len(csv_files) == 0:
        from data.generate_dataset import generate_credit_dataset
        print(f"[WARN] No CSV dataset found in {data_dir}. Generating synthetic credit dataset...")
        df = generate_credit_dataset()
        df.to_csv(config.DATASET_PATH, index=False)
        return df

    # Pick the latest modified CSV file
    latest_csv = max(csv_files, key=os.path.getmtime)
    print(f"[AUTO-DETECT] Loading dataset file: {latest_csv.name}")
    return pd.read_csv(latest_csv)
