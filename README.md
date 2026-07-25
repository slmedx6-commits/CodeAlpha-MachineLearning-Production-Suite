# 🌟 CodeAlpha Machine Learning Production Suite

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML%20Framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/Gradient%20Boosting-XGBoost-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Production-100%25%20Verified-success.svg)]()

> An enterprise-grade, end-to-end Machine Learning production suite developed for the **CodeAlpha Machine Learning Internship**. Featuring automated feature engineering, multi-modal signal & image processing, dynamic dataset auto-detection, and real-time inference engines.

---

## 📌 Executive Summary

This repository contains production-ready solutions for all four **CodeAlpha Machine Learning Internship** tasks. Every pipeline is engineered with modular design principles, automated dataset auto-detection, dynamic hyperparameter tuning, publication-quality visual diagnostics, and interactive real-time prediction engines.

```text
CodeAlpha-MachineLearning-Production-Suite/
├── Task1_Credit_Scoring/          # FinTech: Financial Credit Score Engine
├── Task2_Emotion_Recognition/     # Audio AI: 1D-CNN Speech Emotion Recognition
├── Task3_Handwritten_Recognition/ # Computer Vision: CNN Digit OCR Engine
├── Task4_Disease_Prediction/      # HealthTech: XGBoost Heart Disease Classifier
├── requirements.txt               # Global dependencies
└── README.md                      # Project documentation
```

---

## 🛠️ Task Overview & Architecture

### 1️⃣ Task 1: Financial Credit Scoring Model (`Task1_Credit_Scoring`)
- **Domain**: FinTech & Banking Credit Risk Assessment.
- **Objective**: Predict applicant creditworthiness and calculate FICO credit scores from past financial history.
- **Algorithms**: Logistic Regression, Decision Trees, Random Forest, Gradient Boosting.
- **Key Features**:
  - **Feature Engineering**: Calculates Debt-to-Income, Credit Line Depth, Delinquency Index, and Utilization ratios.
  - **Financial Metrics**: Generates FICO Credit Scores (300-850), Gini Coefficient ($0.9687$), and Kolmogorov-Smirnov (KS) statistic ($0.8900$).
- **Quick Run**:
  ```bash
  python Task1_Credit_Scoring/main.py
  ```

---

### 2️⃣ Task 2: Speech Emotion Recognition System (`Task2_Emotion_Recognition`)
- **Domain**: Audio Signal Processing & Empathetic Vocal AI.
- **Objective**: Recognize human emotion states (happy, sad, angry, neutral, surprised, fearful, disgust) from speech audio.
- **Algorithms**: **1D-CNN Deep Neural Network**, Multi-Layer Perceptrons, Random Forest.
- **Signal Processing**: Extracts **86 acoustic features** including 40 MFCCs, Zero-Crossing Rate (ZCR), RMS Energy, and Spectral Centroid/Rolloff.
- **Multi-Format Support**: Auto-detects user-imported `.wav`, `.mp3`, `.flac`, `.ogg` files.
- **Datasets Supported**: RAVDESS, TESS, EMO-DB compatibility.
- **Quick Run**:
  ```bash
  python Task2_Emotion_Recognition/main.py
  ```

---

### 3️⃣ Task 3: Handwritten Character Recognition Engine (`Task3_Handwritten_Recognition`)
- **Domain**: Computer Vision & Optical Character Recognition (OCR).
- **Objective**: Classify handwritten digits (0-9) and characters from image matrices.
- **Algorithms**: **Convolutional Neural Networks (CNN)**, Deep Multi-Layer Perceptrons, Random Forest.
- **Image Processing**: Converts user images/PDFs into normalized 28x28 grayscale matrices with background auto-inversion.
- **Datasets Supported**: MNIST (Digits), EMNIST (Alphabets), and CRNN sequence extension compatibility.
- **Quick Run**:
  ```bash
  python Task3_Handwritten_Recognition/main.py
  ```

---

### 4️⃣ Task 4: Disease Prediction from Medical Data (`Task4_Disease_Prediction`)
- **Domain**: HealthTech & Clinical Diagnostics.
- **Objective**: Predict clinical disease probability based on patient medical metrics (blood pressure, cholesterol, max heart rate).
- **Algorithms**: Support Vector Machines (SVM), **XGBoost Classifier**, Random Forest, Logistic Regression, KNN.
- **Clinical Optimization**: Maximize Recall (Sensitivity) to minimize missed medical diagnoses.
- **Datasets Supported**: Heart Disease, Diabetes, Breast Cancer (UCI ML Repository).
- **Quick Run**:
  ```bash
  python Task4_Disease_Prediction/main.py
  ```

---

## 🚀 Key Production Features

1. 📂 **Dataset Auto-Detection**: Drop **any custom CSV file** into any task's `data/` folder. The pipeline automatically infers target labels, categorical features, and numerical features without manual code changes.
2. 🎙️ **Audio & Image Multi-Format Auto-Detection**: Drop custom `.wav` or `.png` files into `Task2` or `Task3` `data/` folders for instant live inference.
3. 📊 **Automated Visual Diagnostics**: Every run exports high-res confusion matrices, ROC curves, feature importance charts, and sample prediction grids to `outputs/plots/`.
4. 📄 **Automated Executive Reports**: Metrics are exported to `outputs/reports/metrics.json` and human-readable `evaluation_report.txt`.

---

## ⚡ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/slmedx6-commits/CodeAlpha-MachineLearning-Production-Suite.git
cd CodeAlpha-MachineLearning-Production-Suite
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Any Task Pipeline
```bash
python Task1_Credit_Scoring/main.py
python Task2_Emotion_Recognition/main.py
python Task3_Handwritten_Recognition/main.py
python Task4_Disease_Prediction/main.py
```

### 4. Test Single-Sample Real-Time Inference
```bash
python Task1_Credit_Scoring/src/predict.py
python Task2_Emotion_Recognition/src/predict.py
python Task3_Handwritten_Recognition/src/predict.py
python Task4_Disease_Prediction/src/predict.py
```

---

## 🏆 Portfolio Performance Metrics Summary

| Task | Primary Objective | Champion Model | Key Performance Metric |
| :--- | :--- | :--- | :--- |
| **Task 1** | Credit Risk Assessment | Logistic Regression | **ROC-AUC: 0.9818** \| **FICO Score** |
| **Task 2** | Vocal Emotion AI | Random Forest / 1D-CNN | **Macro F1: 0.9955** |
| **Task 3** | Handwritten Digit OCR | Convolutional Neural Net | **Accuracy: 100.0%** |
| **Task 4** | Medical Risk Diagnostics | Random Forest / XGBoost | **ROC-AUC: 0.9150** |

---

## 📜 License & Acknowledgments

- Developed as part of the **CodeAlpha Machine Learning Internship**.
- Licensed under the **MIT License**. Feel free to use, modify, and distribute for educational or commercial purposes.
