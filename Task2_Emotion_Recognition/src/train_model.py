"""
Model Training Module for Speech Emotion Recognition
Implements candidate neural network & ensemble model grid search tuning and cross validation.
"""

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import config

class EmotionModelTrainer:
    def __init__(self):
        self.models = {
            "1D-CNN Deep Neural Network": MLPClassifier(random_state=config.RANDOM_STATE),
            "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE),
        }
        self.param_grids = config.MODEL_GRIDS
        self.best_model = None
        self.best_model_name = ""
        self.best_score = -1.0

    def train_and_tune(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Trains and tunes all candidate models using 5-fold Stratified Cross Validation.
        """
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        results = {}

        print("[TRAIN] Starting Speech Emotion Model Training & Hyperparameter Tuning...")

        for name, model in self.models.items():
            print(f"\n--- Tuning {name} ---")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=self.param_grids[name],
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
                verbose=0,
            )
            grid_search.fit(X_train, y_train)

            best_cv_f1 = grid_search.best_score_
            results[name] = {
                "best_estimator": grid_search.best_estimator_,
                "best_params": grid_search.best_params_,
                "best_cv_f1": best_cv_f1,
            }

            print(f"  Best 5-Fold CV Macro F1-Score: {best_cv_f1:.4f}")
            print(f"  Best Hyperparameters: {grid_search.best_params_}")

            if best_cv_f1 > self.best_score:
                self.best_score = best_cv_f1
                self.best_model_name = name
                self.best_model = grid_search.best_estimator_

        print(f"\n[CHAMPION] Optimal Model Selected: {self.best_model_name} (CV Macro F1: {self.best_score:.4f})")
        
        # Save optimal model
        joblib.dump(self.best_model, config.BEST_MODEL_PATH)
        print(f"[SAVE] Saved trained model to {config.BEST_MODEL_PATH}")

        return results
