"""Telco subscriber dataset ingestion, sanitization, and deterministic cohort generation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
]
TARGET_COLUMN = "Churn"


def sanitize_telco_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco records, coercing whitespace TotalCharges and normalizing binary labels."""
    cleaned = df.copy()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
        cleaned = cleaned.dropna(subset=["TotalCharges"])

    if TARGET_COLUMN in cleaned.columns:
        if cleaned[TARGET_COLUMN].dtype == object or pd.api.types.is_string_dtype(cleaned[TARGET_COLUMN]):
            cleaned[TARGET_COLUMN] = (
                cleaned[TARGET_COLUMN].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
            )
        else:
            cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    return cleaned.reset_index(drop=True)


def load_and_clean_telco_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an external Telco CSV export and apply schema sanitization."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Telco CSV file not found: {path}")
    raw_df = pd.read_csv(path)
    return sanitize_telco_dataframe(raw_df)


def generate_synthetic_telco_data(n_subscribers: int = 3_000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic Telco subscriber cohorts with realistic churn hazard dynamics."""
    if n_subscribers < 50:
        raise ValueError("n_subscribers must be at least 50.")

    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, size=n_subscribers)
    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_subscribers,
        p=[0.55, 0.23, 0.22],
    )
    internet = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_subscribers,
        p=[0.44, 0.34, 0.22],
    )
    online_sec = np.where(
        internet == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_subscribers, p=[0.38, 0.62]),
    )
    tech_support = np.where(
        internet == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_subscribers, p=[0.40, 0.60]),
    )
    payment = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_subscribers,
        p=[0.34, 0.22, 0.22, 0.22],
    )
    paperless = rng.choice(["Yes", "No"], size=n_subscribers, p=[0.60, 0.40])
    senior = rng.choice([0, 1], size=n_subscribers, p=[0.84, 0.16])

    base_charge = np.where(internet == "Fiber optic", 78.0, np.where(internet == "DSL", 52.0, 24.0))
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0.0, 11.5, size=n_subscribers), 18.25, 119.75), 2
    )
    total_charges_num = np.round(monthly_charges * np.maximum(tenure, 1) + rng.normal(0.0, 20.0, size=n_subscribers), 2)
    total_charges_str = np.where(tenure == 0, " ", np.clip(total_charges_num, 0.0, None).astype(str))

    # Log-odds hazard model reflecting empirical Telco churn drivers
    logit = (
        -1.65
        + np.where(contracts == "Month-to-month", 1.35, np.where(contracts == "One year", -0.45, -1.25))
        + np.where(internet == "Fiber optic", 0.65, 0.0)
        + np.where(online_sec == "No", 0.35, 0.0)
        + np.where(payment == "Electronic check", 0.45, 0.0)
        - 0.032 * tenure
        + 0.008 * (monthly_charges - 60.0)
        + 0.25 * senior
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn_labels = np.where(rng.random(n_subscribers) < probs, "Yes", "No")

    raw_df = pd.DataFrame(
        {
            "customerID": [f"SUB-{10000 + i}" for i in range(n_subscribers)],
            "SeniorCitizen": senior,
            "tenure": tenure,
            "Contract": contracts,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "TechSupport": tech_support,
            "PaymentMethod": payment,
            "PaperlessBilling": paperless,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn_labels,
        }
    )
    return sanitize_telco_dataframe(raw_df)
