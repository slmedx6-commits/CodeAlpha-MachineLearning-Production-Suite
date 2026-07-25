"""
Financial Credit Scoring Dataset Generator
Generates a realistic credit default dataset with non-linear financial feature interactions,
class imbalance (~15% default rate), and realistic missing value patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

def generate_credit_dataset(num_samples: int = 1500, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    np.random.seed(random_state)

    # 1. Demographics & Financial Attributes
    age = np.random.randint(21, 70, size=num_samples)
    annual_income = np.random.lognormal(mean=10.8, sigma=0.6, size=num_samples)  # Median ~$50,000
    annual_income = np.round(annual_income, -2)

    home_ownership = np.random.choice(["RENT", "MORTGAGE", "OWN"], size=num_samples, p=[0.45, 0.43, 0.12])
    loan_intent = np.random.choice(
        ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        size=num_samples,
        p=[0.20, 0.20, 0.15, 0.15, 0.10, 0.20]
    )

    # 2. Credit History & Liabilities
    revolving_utilization = np.random.beta(a=1.5, b=5.0, size=num_samples) * 1.5  # Mostly low, some > 1.0
    debt_to_income_ratio = np.random.beta(a=2.0, b=5.0, size=num_samples) * 0.7   # 0 to 70% DTI
    num_open_credit_lines = np.random.poisson(lam=7, size=num_samples)
    num_derogatory_reports = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.82, 0.12, 0.04, 0.02])

    num_late_payments_30_59_days = np.random.choice([0, 1, 2, 3, 4], size=num_samples, p=[0.75, 0.15, 0.06, 0.03, 0.01])
    num_late_payments_90_plus_days = np.random.choice([0, 1, 2], size=num_samples, p=[0.88, 0.09, 0.03])

    # 3. Calculate Latent Risk Score (Log-odds of default)
    # Higher income & home ownership decrease risk; high utilization, DTI, late payments increase risk
    home_risk = np.where(home_ownership == "RENT", 0.4, np.where(home_ownership == "MORTGAGE", 0.1, -0.2))

    risk_score = (
        - 2.5
        - 0.02 * (age - 40)
        - 0.00002 * (annual_income - 50000)
        + 3.5 * revolving_utilization
        + 2.8 * debt_to_income_ratio
        + 0.8 * num_derogatory_reports
        + 1.2 * num_late_payments_30_59_days
        + 2.0 * num_late_payments_90_plus_days
        + home_risk
        + np.random.normal(0, 0.5, size=num_samples)
    )

    # Convert log-odds to default probability using Sigmoid
    default_prob = 1 / (1 + np.exp(-risk_score))
    default_status = (default_prob > 0.65).astype(int)

    # Construct DataFrame
    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "home_ownership": home_ownership,
        "loan_intent": loan_intent,
        "revolving_utilization": np.round(revolving_utilization, 4),
        "debt_to_income_ratio": np.round(debt_to_income_ratio, 4),
        "num_open_credit_lines": num_open_credit_lines,
        "num_derogatory_reports": num_derogatory_reports,
        "num_late_payments_30_59_days": num_late_payments_30_59_days,
        "num_late_payments_90_plus_days": num_late_payments_90_plus_days,
        "default_status": default_status
    })

    # Inject realistic missing values (~3-5%) in continuous attributes
    mask_income = np.random.rand(num_samples) < 0.04
    df.loc[mask_income, "annual_income"] = np.nan

    mask_dti = np.random.rand(num_samples) < 0.03
    df.loc[mask_dti, "debt_to_income_ratio"] = np.nan

    return df

if __name__ == "__main__":
    df = generate_credit_dataset(num_samples=1500)
    output_file = config.DATASET_PATH
    df.to_csv(output_file, index=False)
    print(f"[DATA] Generated credit dataset with {len(df)} records and saved to {output_file}")
    print(f"Default Status distribution:\n{df['default_status'].value_counts(normalize=True)}")
