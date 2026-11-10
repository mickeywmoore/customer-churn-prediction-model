# ChurnGuard: Telco Subscriber Churn & Retention ROI Engine

[![ChurnGuard CI Pipeline](https://github.com/mickeywmoore/customer-churn-prediction-model/actions/workflows/ci.yml/badge.svg)](https://github.com/mickeywmoore/customer-churn-prediction-model/actions/workflows/ci.yml)

A modular Python CLI and leakage-safe machine learning pipeline for telecommunications subscriber churn classification, probability threshold optimization, and expected campaign ROI simulation.

---

## Engineering Architecture

1. **Schema Sanitization & Cohort Ingestion (`src/churnguard/data.py`)**
   * Ingests raw Telco CSV exports (coercing malformed whitespace `TotalCharges` entries and stripping PII/identifiers) or generates deterministic subscriber cohorts modeled on empirical hazard dynamics.
2. **Leakage-Free Preprocessing & Model Benchmarking (`src/churnguard/modeling.py`)**
   * Encapsulates `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` inside Scikit-learn `ColumnTransformer` + `Pipeline` graphs fit strictly on stratified training folds.
   * Benchmarks class-balanced `LogisticRegression` against `HistGradientBoostingClassifier` (`gbdt`).
3. **Expected Retention ROI Threshold Sweep (`find_roi_optimal_threshold`)**
   * Sweeps decision cutoffs ($p \in [0.20, 0.80]$) against retention campaign economics (saved LTV, outreach cost, and conversion rate) rather than relying on naive $0.50$ accuracy.
4. **CLI Runner & Artifact Serialization (`src/churnguard/cli.py`)**
   * Exports JSON evaluation telemetry and serializes the highest-ROI `Pipeline` via `joblib`.

---

## Repository Structure

```text
customer-churn-prediction-model/
├── .github/workflows/ci.yml  # Automated Python 3.11 & 3.12 CI test matrix
├── pyproject.toml
├── README.md
├── src/churnguard/
│   ├── __init__.py
│   ├── cli.py                # CLI entry point (churnguard evaluate)
│   ├── data.py               # CSV sanitization & synthetic cohort generator
│   └── modeling.py           # ColumnTransformer pipelines & ROI threshold optimizer
└── tests/
    └── test_churnguard.py    # Unit & end-to-end CLI integration tests
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Benchmark Logistic Regression vs. Gradient Boosted Trees and serialize winning pipeline
churnguard evaluate --subscribers 3000 --model compare --output-json artifacts/metrics.json --save-model artifacts/winner.joblib

# Run external Telco CSV dataset
churnguard evaluate --csv path/to/telco_churn.csv --model compare

# Execute automated test suite
python -m unittest discover -s tests -v
```
