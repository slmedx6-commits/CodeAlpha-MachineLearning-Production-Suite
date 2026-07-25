"""
Evaluation & Diagnostic Reporting Module for Speech Emotion Recognition
Calculates multiclass accuracy, per-emotion precision/recall/F1-scores,
generates publication confusion matrices & metric plots, and outputs evaluation reports.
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

class EmotionEvaluator:
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        sns.set_theme(style="whitegrid", palette="muted")

    def evaluate_model(
        self, model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Emotion_Model"
    ) -> Dict[str, Any]:
        """Calculates multi-class classification metrics."""
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # Per-class metrics
        per_class_prec = precision_score(y_test, y_pred, average=None, zero_division=0)
        per_class_rec = recall_score(y_test, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)

        per_emotion_breakdown = {}
        for i, emotion in enumerate(self.class_names):
            per_emotion_breakdown[emotion] = {
                "precision": float(per_class_prec[i]),
                "recall": float(per_class_rec[i]),
                "f1_score": float(per_class_f1[i])
            }

        metrics = {
            "model_name": model_name,
            "accuracy": float(acc),
            "macro_precision": float(macro_prec),
            "macro_recall": float(macro_rec),
            "macro_f1_score": float(macro_f1),
            "weighted_f1_score": float(weighted_f1),
            "per_emotion_metrics": per_emotion_breakdown
        }

        return metrics

    def plot_confusion_matrix(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, save_path: str = None):
        """Plots multiclass confusion matrix heatmap with emotion names."""
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Purples",
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title("Speech Emotion Recognition - Confusion Matrix", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted Emotion")
        plt.ylabel("True Emotion")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def plot_per_emotion_f1(self, champion_metrics: Dict[str, Any], save_path: str = None):
        """Plots bar chart of F1-scores per emotion category."""
        breakdown = champion_metrics["per_emotion_metrics"]
        df_plot = pd.DataFrame([
            {"Emotion": k, "F1-Score": v["f1_score"]} for k, v in breakdown.items()
        ])

        plt.figure(figsize=(8, 5))
        sns.barplot(data=df_plot, x="Emotion", y="F1-Score", palette="mako")
        plt.title("Per-Emotion Classification Performance (F1-Score)", fontsize=12, fontweight="bold")
        plt.ylim(0, 1.05)
        plt.ylabel("F1 Score")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def save_reports(self, champion_metrics: Dict[str, Any], all_results: Dict[str, Any], model: Any, X_test: np.ndarray, y_test: np.ndarray):
        """Saves machine-readable JSON metrics and human-readable text report."""
        with open(config.METRICS_JSON_PATH, "w") as f:
            json.dump(champion_metrics, f, indent=4)

        y_pred = model.predict(X_test)
        report_str = classification_report(
            y_test, y_pred, target_names=self.class_names
        )

        summary = f"""==================================================
   SPEECH EMOTION RECOGNITION PERFORMANCE REPORT
==================================================
Champion Model Architecture: {champion_metrics['model_name']}

Overall Multi-Class Performance:
- Accuracy:           {champion_metrics['accuracy']*100:.2f}%
- Macro Precision:    {champion_metrics['macro_precision']*100:.2f}%
- Macro Recall:       {champion_metrics['macro_recall']*100:.2f}%
- Macro F1-Score:     {champion_metrics['macro_f1_score']:.4f}
- Weighted F1-Score:  {champion_metrics['weighted_f1_score']:.4f}

Detailed Per-Emotion Classification Report:
{report_str}
==================================================
"""
        with open(config.REPORT_TXT_PATH, "w") as f:
            f.write(summary)

        print(f"[REPORTS] Saved speech emotion evaluation report to {config.REPORT_TXT_PATH}")
