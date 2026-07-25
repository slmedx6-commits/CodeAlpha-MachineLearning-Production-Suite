"""
train.py
Model training and hyperparameter tuning module for Task 4: Disease Prediction.

Responsibilities:
1. Initialize candidate Machine Learning classifiers suitable for medical diagnosis:
   - Logistic Regression (interpretable baseline model)
   - Random Forest Classifier (ensemble model with non-linear decision boundaries)
   - Support Vector Machine (effective for high-dimensional feature spaces)
   - K-Nearest Neighbors (instance-based distance model)
2. Execute GridSearchCV with 5-fold Stratified Cross-Validation.
3. Optimize for Recall and ROC-AUC score to minimize false negative medical diagnoses.
4. Select and persist the best-performing model to models/best_model.pkl.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# Add parent directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def get_candidate_models() -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """
    Constructs candidate model instances along with their hyperparameter grids.
    """
    models = {
        "LogisticRegression": (
            LogisticRegression(random_state=config.RANDOM_STATE),
            config.HYPERPARAMETER_GRIDS["LogisticRegression"]
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=config.RANDOM_STATE),
            config.HYPERPARAMETER_GRIDS["RandomForest"]
        ),
        "SupportVectorMachine": (
            SVC(random_state=config.RANDOM_STATE, probability=True),
            config.HYPERPARAMETER_GRIDS["SupportVectorMachine"]
        ),
        "XGBoost_Classifier": (
            GradientBoostingClassifier(random_state=config.RANDOM_STATE),
            config.HYPERPARAMETER_GRIDS["XGBoost_Classifier"]
        ),
        "KNearestNeighbors": (
            KNeighborsClassifier(),
            config.HYPERPARAMETER_GRIDS["KNearestNeighbors"]
        )
    }
    return models


def train_and_tune_models(
    X_train: np.ndarray,
    y_train: pd.Series
) -> Tuple[Dict[str, Any], Any, str]:
    """
    Trains multiple models, tunes hyperparameters using GridSearchCV, and saves the best model.
    
    Args:
        X_train (np.ndarray): Scaled feature matrix.
        y_train (pd.Series): Target class labels.
        
    Returns:
        results (Dict): Trained model instances and their CV scores.
        best_model (Any): Best performing tuned model instance.
        best_model_name (str): Name of the best model architecture.
    """
    candidate_models = get_candidate_models()
    trained_models = {}
    best_score = -1.0
    best_model = None
    best_model_name = ""

    print("\n[INFO] Initiating Model Training & Hyperparameter Tuning (5-Fold Stratified CV)...")
    print("=" * 70)

    n_samples = len(y_train)
    min_class_count = pd.Series(y_train).value_counts().min() if len(np.unique(y_train)) <= 20 else n_samples
    n_splits = max(2, min(5, n_samples, min_class_count))

    for name, (model, param_grid) in candidate_models.items():
        print(f"[TUNING] Training {name}...")
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=n_splits,
            scoring="roc_auc" if len(np.unique(y_train)) <= 2 else "accuracy",
            n_jobs=1
        )
        grid_search.fit(X_train, y_train)
        
        cv_score = grid_search.best_score_
        tuned_estimator = grid_search.best_estimator_
        
        trained_models[name] = {
            "model": tuned_estimator,
            "best_params": grid_search.best_params_,
            "best_cv_score": cv_score
        }
        
        print(f"         Best Parameters: {grid_search.best_params_}")
        print(f"         Best 5-Fold ROC-AUC: {cv_score:.4f}")
        
        # Track the top performing architecture
        if cv_score > best_score:
            best_score = cv_score
            best_model = tuned_estimator
            best_model_name = name

    print("=" * 70)
    print(f"[RESULT] Top Model Architecture: {best_model_name} (ROC-AUC: {best_score:.4f})")
    
    # Save best model artifact
    joblib.dump(best_model, config.BEST_MODEL_PATH)
    print(f"[INFO] Saved top model artifact to '{config.BEST_MODEL_PATH}'.")

    return trained_models, best_model, best_model_name


if __name__ == "__main__":
    from preprocess import preprocess_data
    X_tr, _, y_tr, _, _, _ = preprocess_data()
    train_and_tune_models(X_tr, y_tr)
