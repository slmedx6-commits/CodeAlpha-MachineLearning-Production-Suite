# Task 2: Speech Emotion Recognition (SER)

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Audio%20Signal%20Processing-purple.svg)
![Status](https://img.shields.io/badge/Submission-Ready-brightgreen.svg)

## 📌 Project Overview
Speech Emotion Recognition (SER) is a core acoustic modeling challenge in modern AI speech systems, enabling applications such as empathetic voice agents, mental health monitoring, and intelligent call center analytics.

This project implements an end-to-end Machine Learning audio processing pipeline for detecting **7 distinct emotion states** (`neutral`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`). The system extracts spectral and temporal acoustic features (MFCCs, ZCR, RMS Energy, Spectral Centroid, Spectral Rolloff), performs feature normalization, and trains candidate Multi-Layer Perceptron (MLP) Neural Networks and Ensemble Classifiers with 5-fold cross-validation.

---

## 📁 Repository Directory Structure

```text
Task2_Emotion_Recognition/
│
├── data/
│   ├── generate_audio_dataset.py  # Acoustic signal & feature dataset generator
│   └── speech_emotion_features.csv# Extracted speech feature dataset (46 features, 7 emotions)
├── models/
│   ├── emotion_model.pkl          # Serialized optimal MLP neural network model
│   ├── scaler.pkl                 # Fitted StandardScaler pipeline artifact
│   └── label_encoder.pkl          # Fitted LabelEncoder for multiclass emotion target
├── outputs/
│   ├── plots/
│   │   ├── confusion_matrix.png   # Multiclass emotion confusion matrix heatmap
│   │   └── per_emotion_metrics.png# Per-emotion F1-score performance bar chart
│   └── reports/
│       ├── evaluation_report.txt  # Human-readable classification performance report
│       └── metrics.json           # Machine-readable JSON summary of metrics
├── src/
│   ├── feature_extraction.py      # Audio signal feature extraction (MFCCs, ZCR, RMS, FFT)
│   ├── data_preprocessing.py      # Target label encoding, scaling, stratified splitting
│   ├── train_model.py             # Candidate model tuning (MLP, Random Forest, Gradient Boosting)
│   ├── evaluate_model.py          # Multiclass evaluation, confusion matrix, & report saving
│   └── predict.py                 # Real-time audio inference module accepting raw audio arrays
├── main.py                        # Master pipeline execution entry point
├── config.py                      # Centralized configuration, hyperparameter grids & paths
├── requirements.txt               # Module dependencies
└── README.md                      # Comprehensive project documentation
```

---

## 🔊 Acoustic Feature Extraction

The pipeline extracts **46 dimensional acoustic feature vectors** from audio signals:

| Feature Category | Features Extracted | Physical / Acoustic Significance |
| :--- | :--- | :--- |
| **MFCCs** | 40 Coefficients (Mean & Std) | Captures timbral & spectral envelope characteristics of human vocal tract |
| **Zero Crossing Rate (ZCR)** | Mean & Std | Measures rate of sign changes; indicates noisiness & unvoiced speech rate |
| **RMS Energy** | Mean & Std | Measures signal intensity & loudness variation across speech frames |
| **Spectral Centroid** | Mean | Brightness / center of mass of the frequency spectrum |
| **Spectral Rolloff** | Mean | Frequency threshold below which 85% of total spectral energy resides |

---

## 🚀 Quickstart & Pipeline Execution

```bash
# Navigate to Task 2 directory
cd CodeAlpha-ML/Task2_Emotion_Recognition

# Run automated audio processing, training, evaluation, & inference pipeline
python main.py
```

### Sample Inference Usage
```python
import numpy as np
from src.predict import EmotionPredictor

# Initialize predictor
predictor = EmotionPredictor()

# Load audio signal numpy array (Sample Rate: 22,050 Hz)
t = np.linspace(0, 2.5, int(22050 * 2.5))
sample_audio = 0.7 * np.sin(2 * np.pi * 320 * t) + 0.05 * np.random.randn(len(t))

# Predict emotion
result = predictor.predict_audio_signal(sample_audio)
print(f"Predicted Emotion: {result['predicted_emotion']}")
print(f"Confidence: {result['confidence_pct']}%")
print(f"Probabilities: {result['emotion_probabilities']}")
```

---

## 📝 License & Internship Accreditation
Developed as part of the **CodeAlpha Machine Learning Internship**.
- **Task**: Task 2 - Speech Emotion Recognition
- **Author**: Machine Learning Intern
