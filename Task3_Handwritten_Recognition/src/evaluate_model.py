"""
Evaluation & Visual Diagnostic Module for Handwritten Character Recognition
Generates confusion matrices, visual sample prediction grids, and outputs classification reports.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

import config

class CharacterEvaluator:
    def __init__(self, class_names: List[str] = config.CLASS_NAMES):
        self.class_names = class_names
        sns.set_theme(style="whitegrid", palette="muted")

    def evaluate_model(
        self, model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Character_Model"
    ) -> Dict[str, Any]:
        """Calculates multiclass accuracy, precision, recall, and F1 scores."""
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        metrics = {
            "model_name": model_name,
            "accuracy": float(acc),
            "macro_precision": float(macro_prec),
            "macro_recall": float(macro_rec),
            "macro_f1_score": float(macro_f1),
        }

        return metrics

    def plot_confusion_matrix(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, save_path: str = None):
        """Plots 10x10 confusion matrix heatmap for digit classes."""
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title("Handwritten Character Recognition - Confusion Matrix", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted Digit Class")
        plt.ylabel("True Digit Class")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def plot_sample_predictions(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, save_path: str = None):
        """Plots a 4x4 grid of sample test images with True vs Predicted labels."""
        y_pred = model.predict(X_test)
        indices = np.random.choice(len(y_test), size=16, replace=False)

        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        fig.suptitle("Sample Test Image Predictions (True vs Pred)", fontsize=14, fontweight="bold")

        for idx, ax in zip(indices, axes.ravel()):
            img_2d = X_test[idx].reshape(28, 28)
            true_lbl = self.class_names[y_test[idx]]
            pred_lbl = self.class_names[y_pred[idx]]

            color = "green" if true_lbl == pred_lbl else "red"
            ax.imshow(img_2d, cmap="gray")
            ax.set_title(f"True: {true_lbl} | Pred: {pred_lbl}", fontsize=9, color=color, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def save_reports(self, champion_metrics: Dict[str, Any], all_results: Dict[str, Any], model: Any, X_test: np.ndarray, y_test: np.ndarray):
        """Saves machine-readable JSON metrics and human-readable evaluation report."""
        with open(config.METRICS_JSON_PATH, "w") as f:
            json.dump(champion_metrics, f, indent=4)

        y_pred = model.predict(X_test)
        report_str = classification_report(
            y_test, y_pred, target_names=self.class_names
        )

        summary = f"""==================================================
   HANDWRITTEN CHARACTER RECOGNITION REPORT
==================================================
Champion Model Architecture: {champion_metrics['model_name']}

Overall Test Performance:
- Accuracy:         {champion_metrics['accuracy']*100:.2f}%
- Macro Precision:  {champion_metrics['macro_precision']*100:.2f}%
- Macro Recall:     {champion_metrics['macro_recall']*100:.2f}%
- Macro F1-Score:   {champion_metrics['macro_f1_score']:.4f}

Detailed Digit-wise Classification Report:
{report_str}
==================================================
"""
        with open(config.REPORT_TXT_PATH, "w") as f:
            f.write(summary)

        print(f"[REPORTS] Saved handwritten character recognition report to {config.REPORT_TXT_PATH}")
