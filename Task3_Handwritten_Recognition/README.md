# Task 3: Handwritten Character Recognition

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Computer%20Vision-blueviolet.svg)
![Status](https://img.shields.io/badge/Submission-Ready-brightgreen.svg)

## 📌 Project Overview
Handwritten Character Recognition is a foundational Computer Vision (CV) problem in Optical Character Recognition (OCR), document digitization, and automated form processing.

This project implements an end-to-end Computer Vision machine learning pipeline for recognizing **handwritten digits (0-9)**. The pipeline ingests 28x28 grayscale image matrices, flattens spatial pixel intensity vectors (784 features), normalizes pixel values, and trains candidate **Deep Multi-Layer Perceptron (MLP) Neural Networks** and **Ensemble Classifiers** via 5-fold Stratified Cross Validation.

---

## 📁 Repository Directory Structure

```text
Task3_Handwritten_Recognition/
│
├── data/
│   ├── generate_character_dataset.py # Synthetic stroke geometry image generator
│   └── handwritten_characters.npz   # Compressed 28x28 image matrices & target labels
├── models/
│   ├── character_model.pkl          # Serialized optimal neural network / vision classifier
│   └── scaler.pkl                   # Fitted pixel intensity StandardScaler artifact
├── outputs/
│   ├── plots/
│   │   ├── confusion_matrix.png     # 10x10 digit confusion matrix heatmap
│   │   └── sample_predictions.png   # 4x4 visual prediction grid (True vs Predicted)
│   └── reports/
│       ├── evaluation_report.txt    # Human-readable digit classification report
│       └── metrics.json             # Machine-readable JSON summary of metrics
├── src/
│   ├── data_preprocessing.py        # Image flattening (28x28 -> 784), scaling, splitting
│   ├── train_cnn.py                 # Candidate Deep MLP Neural Network tuning
│   ├── evaluate_model.py            # Multiclass evaluation & visual prediction grid plotting
│   └── predict.py                   # Real-time inference engine accepting 28x28 arrays / image files
├── main.py                          # Master execution entry point
├── config.py                        # Centralized configuration, hyperparameter grids & paths
├── requirements.txt                 # Module dependencies
└── README.md                        # Comprehensive project documentation
```

---

## 🚀 Quickstart & Pipeline Execution

```bash
# Navigate to Task 3 directory
cd CodeAlpha-ML/Task3_Handwritten_Recognition

# Run complete automated training, visual plotting, & sample inference
python main.py
```

### Sample Inference Usage
```python
import numpy as np
from src.predict import CharacterRecognizer

# Initialize recognizer
recognizer = CharacterRecognizer()

# Load custom 28x28 grayscale image array or image file
result = recognizer.predict_image_file("path/to/handwritten_digit.png")

print(f"Predicted Digit: {result['predicted_character']}")
print(f"Confidence: {result['confidence_pct']}%")
print(f"Top 3 Predictions: {result['top3_predictions']}")
```

---

## 📝 License & Internship Accreditation
Developed as part of the **CodeAlpha Machine Learning Internship**.
- **Task**: Task 3 - Handwritten Character Recognition
- **Author**: Machine Learning Intern
