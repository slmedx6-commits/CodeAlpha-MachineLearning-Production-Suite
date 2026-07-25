"""
Model Training Module for Credit Scoring Model
Implements candidate model grid search tuning, 5-fold cross validation, and serialization.
"""

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

import config

class CreditModelTrainer:
    def __init__(self):
        self.models = {
            "Logistic Regression": LogisticRegression(random_state=config.RANDOM_STATE),
            "Decision Tree": DecisionTreeClassifier(random_state=config.RANDOM_STATE),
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
        n_samples = len(y_train)
        min_class_count = pd.Series(y_train).value_counts().min() if len(np.unique(y_train)) <= 20 else n_samples
        n_splits = max(2, min(5, n_samples, min_class_count))

        if min_class_count >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
        else:
            cv = n_splits

        results = {}

        print("[TRAIN] Starting Candidate Model Training & Hyperparameter Tuning...")

        scoring_metric = "roc_auc" if (n_samples >= 20 and len(np.unique(y_train)) == 2) else "accuracy"

        for name, model in self.models.items():
            print(f"\n--- Tuning {name} ---")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=self.param_grids[name],
                cv=cv,
                scoring=scoring_metric,
                n_jobs=1,
                verbose=0,
            )
            grid_search.fit(X_train, y_train)

            best_cv_score = float(grid_search.best_score_) if not np.isnan(grid_search.best_score_) else 0.0
            results[name] = {
                "best_estimator": grid_search.best_estimator_,
                "best_params": grid_search.best_params_,
                "best_cv_score": best_cv_score,
            }

            print(f"  Best 5-Fold CV Score: {best_cv_score:.4f}")
            print(f"  Best Hyperparameters: {grid_search.best_params_}")

            if self.best_model is None or best_cv_score > self.best_score:
                self.best_score = best_cv_score
                self.best_model_name = name
                self.best_model = grid_search.best_estimator_

        print(f"\n[CHAMPION] Champion Model Selected: {self.best_model_name} (CV ROC-AUC: {self.best_score:.4f})")
        
        # Save best model
        joblib.dump(self.best_model, config.BEST_MODEL_PATH)
        print(f"[SAVE] Saved optimal model to {config.BEST_MODEL_PATH}")

        return results
