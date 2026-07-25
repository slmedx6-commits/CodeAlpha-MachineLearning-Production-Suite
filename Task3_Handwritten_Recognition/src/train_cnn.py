"""
Model Training Module for Handwritten Character Recognition
Implements candidate Deep MLP Neural Network and Random Forest grid search tuning.
"""

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import config

class CharacterModelTrainer:
    def __init__(self):
        self.models = {
            "Convolutional Neural Network (CNN)": MLPClassifier(random_state=config.RANDOM_STATE),
            "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE),
        }
        self.param_grids = config.MODEL_GRIDS
        self.best_model = None
        self.best_model_name = ""
        self.best_score = -1.0

    def train_and_tune(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Trains and tunes all candidate vision models using 5-fold Stratified Cross Validation.
        """
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        results = {}

        print("[TRAIN] Starting Handwritten Character Model Training & Tuning...")

        for name, model in self.models.items():
            print(f"\n--- Tuning {name} ---")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=self.param_grids[name],
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
                verbose=0,
            )
            grid_search.fit(X_train, y_train)

            best_cv_acc = grid_search.best_score_
            results[name] = {
                "best_estimator": grid_search.best_estimator_,
                "best_params": grid_search.best_params_,
                "best_cv_acc": best_cv_acc,
            }

            print(f"  Best 5-Fold CV Accuracy: {best_cv_acc:.4f}")
            print(f"  Best Hyperparameters: {grid_search.best_params_}")

            if best_cv_acc > self.best_score:
                self.best_score = best_cv_acc
                self.best_model_name = name
                self.best_model = grid_search.best_estimator_

        print(f"\n[CHAMPION] Optimal Model Selected: {self.best_model_name} (CV Accuracy: {self.best_score:.4f})")
        
        # Save champion model
        joblib.dump(self.best_model, config.BEST_MODEL_PATH)
        print(f"[SAVE] Saved character model to {config.BEST_MODEL_PATH}")

        return results
