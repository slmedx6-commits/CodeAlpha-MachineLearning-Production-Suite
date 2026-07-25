# Task 1: Financial Credit Scoring Model

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Financial%20ML-green.svg)
![Status](https://img.shields.io/badge/Submission-Ready-brightgreen.svg)

## 📌 Project Overview
This project presents an end-to-end Financial Machine Learning Credit Risk Classifier designed to assess borrower default risk, compute FICO-aligned Credit Risk Scores (300-850), and provide automated underwriting decisioning ("Approve", "Review", "Decline").

In financial credit risk modeling, model interpretability and risk calibration are as critical as discriminatory power. This pipeline implements rigorous data preprocessing, stratified train-test splitting, hyperparameter tuning via 5-fold Stratified Cross-Validation, and specialized financial risk metrics (**Gini Coefficient** & **Kolmogorov-Smirnov / KS Statistic**).

---

## 📁 Project Architecture & Directory Structure

```text
Task1_Credit_Scoring/
│
├── data/
│   ├── generate_dataset.py        # Synthetic credit dataset generator with financial distributions
│   └── credit_data.csv            # Financial credit applicant records dataset
├── models/
│   ├── credit_model.pkl           # Serialized champion classification model
│   └── scaler.pkl                 # Fitted preprocessor pipeline artifact
├── outputs/
│   ├── plots/
│   │   ├── confusion_matrix.png   # Diagnostic true vs predicted label matrix heatmap
│   │   ├── feature_importance.png # Top financial feature importance rankings
│   │   └── roc_curve.png          # Comparative Receiver Operating Characteristic curves
│   └── reports/
│       ├── evaluation_report.txt  # Human-readable executive evaluation summary
│       └── metrics.json           # Machine-readable JSON summary of metrics
├── src/
│   ├── data_preprocessing.py      # Missing value imputation, One-Hot encoding, scaling, splitting
│   ├── train_model.py             # Candidate model grid search tuning & cross-validation
│   ├── evaluate_model.py          # Financial metric computation (ROC-AUC, Gini, KS) & plotting
│   └── predict.py                 # Real-time inference engine mapping probability to 300-850 score
├── main.py                        # Automated end-to-end pipeline execution script
├── config.py                      # Centralized configuration, hyperparameter grids & paths
├── requirements.txt               # Module dependencies
└── README.md                      # Comprehensive project documentation
```

---

## 📊 Credit Features & Risk Variables

The dataset captures key creditworthiness indicators across borrower demographics, credit history, and liabilities:

| Feature Name | Description | Attribute Type | Financial Significance |
| :--- | :--- | :--- | :--- |
| `age` | Borrower age in years | Continuous | Demographic baseline |
| `annual_income` | Annual gross income ($) | Continuous | Income capacity |
| `home_ownership` | Housing status (`RENT`, `OWN`, `MORTGAGE`) | Categorical | Asset stability |
| `loan_intent` | Purpose of loan application | Categorical | Debt purpose |
| `revolving_utilization` | Credit balance relative to total credit limit | Continuous | High utilization indicates financial strain |
| `debt_to_income_ratio` | Total monthly debt obligations / Gross income | Continuous | Capacity to absorb additional debt |
| `num_open_credit_lines` | Count of active credit accounts | Continuous | Credit depth |
| `num_derogatory_reports` | Major public record adverse entries | Discrete | Historical default indicator |
| `num_late_payments_30_59_days` | Past due delinquency instances (30-59 days) | Discrete | Early warning signal |
| `num_late_payments_90_plus_days` | Severe past due delinquency (90+ days) | Discrete | High default probability indicator |
| **`default_status`** | **Credit Outcome (1 = Default/High Risk, 0 = Non-Default)** | **Binary Target** | **Target Class** |

---

## ⚙️ Methodology & Engineering Workflow

1. **Synthetic Financial Data Modeling**:
   - Simulated 1,500 realistic applicant records incorporating non-linear log-odds equations, correlated risk factors, and realistic missing values.
2. **Preprocessing Pipeline**:
   - Median imputation for missing financial continuous variables.
   - Mode imputation and One-Hot Encoding for categorical features (`home_ownership`, `loan_intent`).
   - `StandardScaler` fitted strictly on training data to prevent data leakage.
3. **Hyperparameter Tuning & Model Selection**:
   - Compared candidate algorithms: **Logistic Regression**, **Random Forest**, and **Gradient Boosting**.
   - Performed 5-Fold Stratified Cross-Validation tuning with `GridSearchCV` optimizing for **ROC-AUC**.
4. **Financial Risk Calibration & Diagnostics**:
   - Evaluated model using Financial Risk Metrics:
     - **Gini Coefficient**: $2 \times \text{AUC} - 1$
     - **KS Statistic**: Maximum distance between True Positive Rate and False Positive Rate.
   - Built inference engine converting raw default probability $p$ into a 300 - 850 score:
     $$\text{Credit Score} = 850 - (p \times 550)$$

---

## 🚀 Quickstart & Pipeline Execution

```bash
# Navigate to Task 1 directory
cd CodeAlpha-ML/Task1_Credit_Scoring

# Run complete automated training, evaluation, and sample inference
python main.py
```

### Sample Inference Usage
```python
from src.predict import CreditScorer

scorer = CreditScorer()

sample = {
    "age": 38,
    "annual_income": 85000.0,
    "home_ownership": "OWN",
    "loan_intent": "HOMEIMPROVEMENT",
    "revolving_utilization": 0.15,
    "debt_to_income_ratio": 0.20,
    "num_open_credit_lines": 10,
    "num_derogatory_reports": 0,
    "num_late_payments_30_59_days": 0,
    "num_late_payments_90_plus_days": 0
}

assessment = scorer.predict_applicant(sample)
print(f"Credit Score: {assessment['credit_score']}")
print(f"Risk Tier: {assessment['risk_tier']}")
print(f"Recommendation: {assessment['recommendation']}")
```

---

## 📝 License & Internship Accreditation
Developed as part of the **CodeAlpha Machine Learning Internship**.
- **Task**: Task 1 - Financial Credit Scoring Model
- **Author**: Machine Learning Intern
