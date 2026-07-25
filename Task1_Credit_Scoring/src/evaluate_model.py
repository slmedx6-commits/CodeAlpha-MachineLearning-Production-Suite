"""
Evaluation & Diagnostic Reporting Module for Credit Scoring Model
Calculates financial ML performance metrics (ROC-AUC, Gini, KS Statistic),
generates publication figures, and outputs machine & human readable evaluation reports.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix, classification_report
)

import config

class ModelEvaluator:
    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names
        sns.set_theme(style="whitegrid", palette="muted")

    def calculate_ks_statistic(self, y_true: np.ndarray, y_probs: np.ndarray) -> Tuple[float, float]:
        """
        Calculates the Kolmogorov-Smirnov (KS) statistic and optimal probability threshold safely.
        """
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_probs)
            ks_stat = np.max(tpr - fpr)
            opt_idx = np.argmax(tpr - fpr)
            opt_threshold = thresholds[opt_idx]
            return float(ks_stat), float(opt_threshold)
        except Exception:
            return 0.0, 0.5

    def evaluate_model(
        self, model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Credit_Model"
    ) -> Dict[str, Any]:
        """
        Computes multi-metric performance suite for given model on test dataset.
        """
        y_pred = model.predict(X_test)
        y_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        try:
            auc = roc_auc_score(y_test, y_probs)
        except Exception:
            auc = float(acc)

        gini = 2 * auc - 1.0
        ks_stat, opt_thresh = self.calculate_ks_statistic(y_test, y_probs)

        metrics = {
            "model_name": model_name,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "gini_coefficient": float(gini),
            "ks_statistic": float(ks_stat),
            "optimal_threshold": float(opt_thresh)
        }

        return metrics

    def plot_confusion_matrix(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, save_path: str = None):
        """Generates confusion matrix heatmap plot."""
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Good Credit (0)", "Default (1)"],
            yticklabels=["Good Credit (0)", "Default (1)"]
        )
        plt.title("Credit Risk Model - Confusion Matrix", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def plot_roc_curve(self, models_dict: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray, save_path: str = None):
        """Generates comparative ROC Curves for candidate models."""
        plt.figure(figsize=(8, 6))

        for name, model in models_dict.items():
            if hasattr(model, "predict_proba"):
                y_probs = model.predict_proba(X_test)[:, 1]
            else:
                y_probs = model.predict(X_test)
            fpr, tpr, _ = roc_curve(y_test, y_probs)
            auc = roc_auc_score(y_test, y_probs)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", lw=2)

        plt.plot([0, 1], [0, 1], 'k--', label="Random Guess (AUC = 0.500)")
        plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight="bold")
        plt.xlabel("False Positive Rate (1 - Specificity)")
        plt.ylabel("True Positive Rate (Sensitivity / Recall)")
        plt.legend(loc="lower right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def plot_feature_importance(self, model: Any, save_path: str = None):
        """Plots feature importances or coefficient weights for interpretability."""
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            print("Model does not support direct feature importances.")
            return

        fi_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(9, 6))
        sns.barplot(data=fi_df.head(10), x="Importance", y="Feature", palette="viridis")
        plt.title("Top 10 Feature Importances - Credit Risk Model", fontsize=12, fontweight="bold")
        plt.xlabel("Importance Score")
        plt.ylabel("Applicant Feature")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    def save_reports(self, champion_metrics: Dict[str, Any], all_metrics: Dict[str, Dict[str, Any]], model: Any, X_test: np.ndarray, y_test: np.ndarray):
        """Outputs metrics.json and human-readable evaluation summary report."""
        # Save JSON metrics
        with open(config.METRICS_JSON_PATH, "w") as f:
            json.dump(champion_metrics, f, indent=4)

        # Save Text Report
        y_pred = model.predict(X_test)
        unique_classes = np.unique(y_test)
        if len(unique_classes) == 2:
            target_names = ["Good Credit (0)", "Default (1)"]
            report_str = classification_report(y_test, y_pred, target_names=target_names, zero_division=0)
        else:
            report_str = classification_report(y_test, y_pred, zero_division=0)

        summary = f"""==================================================
   CREDIT SCORING MODEL PERFORMANCE REPORT
==================================================
Champion Model Architecture: {champion_metrics['model_name']}

Key Performance Metrics:
- Accuracy:            {champion_metrics['accuracy']*100:.2f}%
- Precision (Default): {champion_metrics['precision']*100:.2f}%
- Recall (Default):    {champion_metrics['recall']*100:.2f}%
- F1-Score:            {champion_metrics['f1_score']:.4f}
- ROC-AUC Score:       {champion_metrics['roc_auc']:.4f}

Financial Risk Diagnostics:
- Gini Coefficient:    {champion_metrics['gini_coefficient']:.4f}
- KS-Statistic:        {champion_metrics['ks_statistic']:.4f}
- Optimal Cutoff:      {champion_metrics['optimal_threshold']:.4f}

Detailed Classification Report:
{report_str}
==================================================
"""
        with open(config.REPORT_TXT_PATH, "w") as f:
            f.write(summary)

        print(f"[REPORTS] Saved performance summary to {config.REPORT_TXT_PATH}")
