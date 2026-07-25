"""
evaluate.py
Model evaluation and visualization module for Task 4: Disease Prediction.

Responsibilities:
1. Compute multi-metric medical diagnostic evaluation:
   - Accuracy
   - Precision
   - Recall / Sensitivity (minimizing missed diagnoses)
   - Specificity
   - F1-Score
   - ROC-AUC Score
2. Generate visualization plots:
   - Confusion Matrix Heatmap
   - Receiver Operating Characteristic (ROC) Curve
   - Feature Importance Analysis Plot
   - Candidate Models Comparison Chart
3. Export clinical evaluation reports to outputs/reports/.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

# Add parent directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def evaluate_single_model(
    model: Any,
    X_test: np.ndarray,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Calculates detailed diagnostic metrics for a given model.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        specificity = 1.0

    try:
        roc_score = float(roc_auc_score(y_test, y_proba))
    except Exception:
        roc_score = float(accuracy_score(y_test, y_pred))

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": roc_score
    }
    return metrics, y_pred, y_proba


def generate_plots(
    models_dict: Dict[str, Any],
    best_model_name: str,
    X_test: np.ndarray,
    y_test: pd.Series,
    feature_names: List[str]
) -> None:
    """
    Generates and saves publication-quality evaluation figures.
    """
    sns.set_theme(style="whitegrid")
    
    # 1. Confusion Matrix for Best Model
    best_model = models_dict[best_model_name]["model"]
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Healthy (0)", "Disease (1)"],
                yticklabels=["Healthy (0)", "Disease (1)"])
    plt.title(f"Confusion Matrix - Best Model ({best_model_name})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Diagnosis")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(str(config.PLOTS_DIR / "confusion_matrix.png"), dpi=300)
    plt.close()

    # 2. Combined ROC Curves
    plt.figure(figsize=(8, 6))
    for name, item in models_dict.items():
        mdl = item["model"]
        if hasattr(mdl, "predict_proba"):
            y_proba = mdl.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
            
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.500)")
    plt.title("ROC Curves Comparison - Disease Prediction", fontsize=14, fontweight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(str(config.PLOTS_DIR / "roc_curve.png"), dpi=300)
    plt.close()

    # 3. Feature Importance Plot (if tree/linear model)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        y_labels = [feature_names[i] for i in indices]
        
        plt.figure(figsize=(9, 6))
        sns.barplot(x=importances[indices], y=y_labels, hue=y_labels, palette="viridis", legend=False)
        plt.title(f"Feature Importance ({best_model_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Relative Importance Score")
        plt.ylabel("Medical Feature")
        plt.tight_layout()
        plt.savefig(str(config.PLOTS_DIR / "feature_importance.png"), dpi=300)
        plt.close()
    elif hasattr(best_model, "coef_"):
        coefs = np.abs(best_model.coef_[0])
        indices = np.argsort(coefs)[::-1]
        y_labels = [feature_names[i] for i in indices]
        
        plt.figure(figsize=(9, 6))
        sns.barplot(x=coefs[indices], y=y_labels, hue=y_labels, palette="magma", legend=False)
        plt.title(f"Absolute Coefficient Weights ({best_model_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Absolute Coefficient Magnitude")
        plt.ylabel("Medical Feature")
        plt.tight_layout()
        plt.savefig(str(config.PLOTS_DIR / "feature_importance.png"), dpi=300)
        plt.close()

    # 4. Model Metrics Comparison Bar Chart
    comparison_data = []
    for name, item in models_dict.items():
        mdl = item["model"]
        m, _, _ = evaluate_single_model(mdl, X_test, y_test)
        m["Model"] = name
        comparison_data.append(m)

    df_comp = pd.DataFrame(comparison_data).melt(id_vars=["Model"], var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_comp, x="Metric", y="Score", hue="Model", palette="tab10")
    plt.title("Candidate Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.ylim(0.5, 1.05)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(str(config.PLOTS_DIR / "model_comparison.png"), dpi=300)
    plt.close()

    print(f"[INFO] Evaluation plots exported cleanly to '{config.PLOTS_DIR}'.")


def generate_reports(
    models_dict: Dict[str, Any],
    best_model_name: str,
    X_test: np.ndarray,
    y_test: pd.Series
) -> Dict[str, Any]:
    """
    Exports summary report files (JSON & formatted TXT).
    """
    all_metrics = {}
    report_lines = []
    report_lines.append("==================================================================")
    report_lines.append("        TASK 4: DISEASE PREDICTION - MODEL EVALUATION REPORT")
    report_lines.append("==================================================================\n")

    for name, item in models_dict.items():
        mdl = item["model"]
        metrics, y_pred, _ = evaluate_single_model(mdl, X_test, y_test)
        all_metrics[name] = metrics
        
        report_lines.append(f"MODEL: {name}")
        report_lines.append("-" * 50)
        for m_name, val in metrics.items():
            report_lines.append(f"  {m_name:<15}: {val:.4f}")
        report_lines.append("\nDetailed Classification Report:")
        report_lines.append(classification_report(y_test, y_pred))
        report_lines.append("=" * 66 + "\n")

    report_lines.append(f"BEST PERFORMING MODEL ARCHITECTURE: {best_model_name}")
    report_lines.append(f"Targeting high recall & ROC-AUC for early medical intervention.")

    # Write text report
    with open(str(config.REPORT_TXT_PATH), "w") as f:
        f.write("\n".join(report_lines))
        
    # Write JSON report
    with open(str(config.METRICS_JSON_PATH), "w") as f:
        json.dump(all_metrics, f, indent=4)

    print(f"[INFO] Evaluation text report saved to '{config.REPORT_TXT_PATH}'.")
    print(f"[INFO] Evaluation metrics JSON saved to '{config.METRICS_JSON_PATH}'.")
    return all_metrics


def evaluate_models(
    models_dict: Dict[str, Any],
    best_model_name: str,
    X_test: np.ndarray,
    y_test: pd.Series,
    feature_names: List[str]
) -> Dict[str, Any]:
    """
    Full evaluation module pipeline execution.
    """
    generate_plots(models_dict, best_model_name, X_test, y_test, feature_names)
    metrics_summary = generate_reports(models_dict, best_model_name, X_test, y_test)
    return metrics_summary


if __name__ == "__main__":
    from preprocess import preprocess_data
    from train import train_and_tune_models
    
    X_tr, X_te, y_tr, y_te, _, features = preprocess_data()
    trained_mdls, best_mdl, best_name = train_and_tune_models(X_tr, y_tr)
    evaluate_models(trained_mdls, best_name, X_te, y_te, features)
