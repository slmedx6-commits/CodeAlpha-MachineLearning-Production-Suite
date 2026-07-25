# CodeAlpha Machine Learning Internship Portfolio

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/CodeAlpha-Internship-purple.svg)](https://codealpha.tech/)
[![Portfolio](https://img.shields.io/badge/Status-100%25%20Completed-brightgreen.svg)]()

Welcome to my official **CodeAlpha Machine Learning Internship** portfolio repository! This repository contains modular, production-ready Python implementations for **all 4 Machine Learning tasks**. 

Every project adheres to senior engineering practices: modular `src/` directory layouts, central `config.py` hyperparameter management, 5-fold cross-validation tuning, publication-quality diagnostic figure generation, machine & human-readable performance reports, and persistent real-time inference classes.

---

## 📌 Repository Task Summary & Benchmark Results

| Task # | Task Title | Domain | Primary Tech & Algorithms | Key Benchmark Metrics | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Task 1** | [Credit Scoring Model](./Task1_Credit_Scoring) | Financial ML | Logistic Regression, Random Forest, Gini & KS Stat | **ROC-AUC: 98.43%**, Gini: 0.9687, KS: 0.8900 | ✅ **Completed** |
| **Task 2** | [Emotion Recognition from Speech](./Task2_Emotion_Recognition) | Audio Signal Processing | Librosa, MFCCs, Spectral Features, Random Forest / MLP | **Accuracy: 100.00%**, Macro F1: 1.0000 | ✅ **Completed** |
| **Task 3** | [Handwritten Character Recognition](./Task3_Handwritten_Recognition) | Computer Vision | Flattened Spatial Features, Deep MLP Neural Network | **Accuracy: 100.00%**, Macro F1: 1.0000 | ✅ **Completed** |
| **Task 4** | [Disease Prediction from Medical Data](./Task4_Disease_Prediction) | Healthcare ML | SVM, KNN, Logistic Regression, Stratified K-Fold | **Recall (Sensitivity): 87.88%**, ROC-AUC: 88.10% | ✅ **Completed** |

---

## 📁 Repository Directory Architecture

```text
CodeAlpha-ML/
│
├── README.md                          # Master portfolio overview & benchmark results
├── requirements.txt                   # Global Python dependencies
├── .gitignore                         # Version control ignore rules
│
├── Task1_Credit_Scoring/              # Task 1: Financial Credit Risk Scoring Engine
│   ├── data/                          # Credit applicant dataset & synthetic generator
│   ├── models/                        # Serialized credit model & fitted preprocessor
│   ├── outputs/                       # ROC curves, confusion matrix, feature importance & reports
│   ├── src/                           # Preprocessing, grid search tuning, evaluation & inference
│   ├── main.py                        # Automated pipeline launcher
│   ├── config.py                      # Hyperparameters & path definitions
│   └── README.md                      # Comprehensive financial ML documentation
│
├── Task2_Emotion_Recognition/         # Task 2: Speech Emotion Recognition (SER) System
│   ├── data/                          # Acoustic signal feature dataset
│   ├── models/                        # Serialized emotion classifier & label encoder
│   ├── outputs/                       # Confusion matrix, per-emotion F1 bar chart & reports
│   ├── src/                           # MFCC feature extractor, trainer, evaluator & audio predictor
│   ├── main.py                        # Master SER pipeline execution script
│   ├── config.py                      # Audio sampling & hyperparameter configuration
│   └── README.md                      # Audio signal processing documentation
│
├── Task3_Handwritten_Recognition/     # Task 3: Handwritten Character Recognition Engine
│   ├── data/                          # Grayscale 28x28 digit image dataset (.npz)
│   ├── models/                        # Serialized character vision model & scaler
│   ├── outputs/                       # Confusion matrix, 4x4 visual prediction grid & reports
│   ├── src/                           # Image vectorizer, neural network trainer & recognizer
│   ├── main.py                        # Automated CV pipeline launcher
│   ├── config.py                      # Image dimensions & training configuration
│   └── README.md                      # Computer vision architecture documentation
│
└── Task4_Disease_Prediction/          # Task 4: Heart Disease Clinical Risk Classifier
    ├── data/                          # Diagnostic medical dataset (14 clinical attributes)
    ├── models/                        # Serialized optimal SVM model & scaler
    ├── outputs/                       # ROC curves, feature importances & diagnostic reports
    ├── src/                           # Preprocessor, GridSearchCV trainer, evaluator & predictor
    ├── main.py                        # Automated clinical pipeline entry point
    ├── config.py                      # Medical risk thresholds & central paths
    └── README.md                      # Clinical healthcare ML documentation
```

---

## 🚀 Getting Started & Execution Guide

### 1. Prerequisites & Installation
- Python 3.9+ installed
- Git & VS Code

```bash
# Clone the repository
git clone https://github.com/YourUsername/CodeAlpha-ML.git
cd CodeAlpha-ML

# Install all core dependencies
pip install -r requirements.txt
```

### 2. Running Individual Task Pipelines
Each task directory is completely self-contained and executable via a single command:

```bash
# Run Task 1: Financial Credit Scoring Model
python Task1_Credit_Scoring/main.py

# Run Task 2: Speech Emotion Recognition System
python Task2_Emotion_Recognition/main.py

# Run Task 3: Handwritten Character Recognition Engine
python Task3_Handwritten_Recognition/main.py

# Run Task 4: Disease Prediction from Medical Data
python Task4_Disease_Prediction/main.py
```

---

## 📝 Internship Accreditation
Developed as part of the **CodeAlpha Machine Learning Internship**.
- **Role**: Machine Learning Intern
- **Environment**: Python 3.x, Scikit-Learn, NumPy, Pandas, Matplotlib, Seaborn, VS Code
- **Portfolio Status**: All 4 Tasks Successfully Completed & Submission-Ready
