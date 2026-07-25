# Task 4: Disease Prediction from Medical Data

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange.svg)
![Status](https://img.shields.io/badge/Submission-Ready-brightgreen.svg)

## 📌 Project Overview
This repository contains an end-to-end Machine Learning solution for predicting heart disease risk based on patient diagnostic parameters. Early disease detection is a critical medical challenge where high model sensitivity (**Recall**) is paramount to ensure high-risk patients are accurately diagnosed and receive immediate clinical attention.

The project follows production-level software engineering standards, featuring a modular project layout, stratified train-test splitting, data deduplication, hyperparameter optimization via 5-fold cross-validation, comprehensive diagnostic metric reporting, and persistent inference modules.

---

## 📁 Repository Directory Structure

```text
Task4_Disease_Prediction/
│
├── data/
│   └── heart.csv                  # Medical diagnostic clinical dataset (14 features)
├── models/
│   ├── best_model.pkl             # Serialized optimal tuned classification model
│   └── scaler.pkl                 # Fitted StandardScaler for data inference normalization
├── outputs/
│   ├── plots/
│   │   ├── confusion_matrix.png   # Heatmap visualization of true vs predicted labels
│   │   ├── feature_importance.png # Relative importance / weight of clinical features
│   │   ├── model_comparison.png   # Multi-metric comparative bar chart across models
│   │   └── roc_curve.png          # Combined Receiver Operating Characteristic curves
│   └── reports/
│       ├── evaluation_report.txt  # Human-readable classification performance report
│       └── metrics.json           # Machine-readable JSON summary of metrics
├── src/
│   ├── preprocess.py              # Data cleaning, deduplication, stratification, & scaling
│   ├── train.py                   # Candidate model instantiation & 5-fold GridSearchCV tuning
│   ├── evaluate.py                # Multi-metric computation & publication figure plotting
│   └── predict.py                 # Real-time inference class for clinical patient samples
├── main.py                        # Automated master pipeline execution entry point
├── config.py                      # Central configuration file for paths & hyperparameters
├── requirements.txt               # Module dependencies
└── README.md                      # Project documentation
```

---

## 📊 Dataset & Features
The model is trained on the UCI Heart Disease Diagnostic Dataset containing **14 clinical attributes**:

| Feature Name | Description | Type |
| :--- | :--- | :--- |
| `age` | Age of patient in years | Continuous |
| `sex` | Gender (1 = Male, 0 = Female) | Binary Categorical |
| `cp` | Chest pain type (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic) | Categorical |
| `trestbps` | Resting blood pressure (in mm Hg on admission) | Continuous |
| `chol` | Serum cholesterol level in mg/dl | Continuous |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = True, 0 = False) | Binary Categorical |
| `restecg` | Resting electrocardiographic results (0, 1, 2) | Categorical |
| `thalach` | Maximum heart rate achieved | Continuous |
| `exang` | Exercise-induced angina (1 = Yes, 0 = No) | Binary Categorical |
| `oldpeak` | ST depression induced by exercise relative to rest | Continuous |
| `slope` | Slope of peak exercise ST segment | Categorical |
| `ca` | Number of major vessels (0-3) colored by fluoroscopy | Discrete |
| `thal` | Thalassemia (1 = Normal, 2 = Fixed defect, 3 = Reversible defect) | Categorical |
| **`target`** | **Heart Disease Status (1 = Disease Present, 0 = Healthy)** | **Binary Target** |

---

## ⚙️ Methodology & ML Pipeline

1. **Exploratory Analysis & Data Hygiene**:
   - Analyzed 1,025 raw clinical records.
   - Identified and removed 723 duplicate record entries to prevent train-test data leakage.
2. **Preprocessing & Feature Scaling**:
   - Split dataset using **Stratified 80/20 Train-Test split** to maintain target class ratio.
   - Applied `StandardScaler` fitted strictly on training data to transform features to zero mean and unit variance.
3. **Model Selection & Hyperparameter Optimization**:
   - Compared 4 diverse ML architectures: **Logistic Regression**, **Random Forest**, **Support Vector Classifier (SVM)**, and **K-Nearest Neighbors (KNN)**.
   - Performed 5-Fold Stratified Cross-Validation with `GridSearchCV` optimizing for **ROC-AUC** and **Recall**.
4. **Evaluation & Artifact Persistence**:
   - Generated confusion matrix, ROC curves, feature importances, and multi-metric comparison plots.
   - Saved fitted scaler and top-performing model to `models/`.

---

## 🏆 Model Performance Summary

| Architecture | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **80.33%** | **78.38%** | **87.88%** | **0.8286** | **0.8810** |
| **Logistic Regression** | 80.33% | 80.00% | 84.85% | 0.8235 | 0.8810 |
| **K-Nearest Neighbors (KNN)** | 80.33% | 78.38% | 87.88% | 0.8286 | 0.8626 |
| **Random Forest** | 77.05% | 78.79% | 78.79% | 0.7879 | 0.8582 |

> **Key Clinical Takeaway**: In medical diagnostics, **Recall (Sensitivity)** is the single most crucial metric because missing a diseased patient (False Negative) carries severe risks. The **SVM / KNN** model achieved an exceptional **87.88% Recall** and **88.10% ROC-AUC**, minimizing missed diagnoses effectively.

---

## 🚀 Quickstart & Usage

### 1. Installation & Environment Setup
```bash
# Clone the repository & navigate to Task 4 directory
cd CodeAlpha-ML/Task4_Disease_Prediction

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Run Complete Automated Pipeline
```bash
python main.py
```

### 3. Run Sample Inference Prediction
```python
from src.predict import DiseasePredictor

# Initialize predictor
predictor = DiseasePredictor()

# Patient clinical profile
patient = {
    "age": 52, "sex": 1, "cp": 0, "trestbps": 125, "chol": 212,
    "fbs": 0, "restecg": 1, "thalach": 168, "exang": 0,
    "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
}

# Run prediction
result = predictor.predict_sample(patient)
print(f"Status: {result['clinical_status']}")
print(f"Disease Risk Probability: {result['disease_probability_pct']}%")
```

---

## 📝 License & Internship Accreditation
Developed as part of the **CodeAlpha Machine Learning Internship**.
- **Author**: Machine Learning Intern
- **Task**: Task 4 - Disease Prediction from Medical Data
