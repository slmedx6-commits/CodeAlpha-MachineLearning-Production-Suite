"""
Model Training Module for Credit Scoring Model
Implements candidate model grid search tuning, 5-fold cross validation, and serialization.
"""

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

import config

class CreditModelTrainer:
    def __init__(self):
        self.models = {
            "Logistic Regression": LogisticRegression(random_state=config.RANDOM_STATE),
            "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE),
            "Gradient Boosting": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        }
        self.param_grids = config.MODEL_GRIDS
        self.best_model = None
        self.best_model_name = ""
        self.best_score = -1.0

    def train_and_tune(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """
        Trains and tunes all candidate models using 5-fold Stratified Cross-Validation.
        Returns evaluation metrics dictionary.
        """
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        results = {}

        print("[TRAIN] Starting Candidate Model Training & Hyperparameter Tuning...")

        for name, model in self.models.items():
            print(f"\n--- Tuning {name} ---")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=self.param_grids[name],
                cv=cv,
                scoring="roc_auc",
                n_jobs=1,
                verbose=0,
            )
            grid_search.fit(X_train, y_train)

            best_cv_auc = grid_search.best_score_
            results[name] = {
                "best_estimator": grid_search.best_estimator_,
                "best_params": grid_search.best_params_,
                "best_cv_auc": best_cv_auc,
            }

            print(f"  Best 5-Fold CV ROC-AUC: {best_cv_auc:.4f}")
            print(f"  Best Hyperparameters: {grid_search.best_params_}")

            if best_cv_auc > self.best_score:
                self.best_score = best_cv_auc
                self.best_model_name = name
                self.best_model = grid_search.best_estimator_

        print(f"\n[CHAMPION] Champion Model Selected: {self.best_model_name} (CV ROC-AUC: {self.best_score:.4f})")
        
        # Save best model
        joblib.dump(self.best_model, config.BEST_MODEL_PATH)
        print(f"[SAVE] Saved optimal model to {config.BEST_MODEL_PATH}")

        return results
