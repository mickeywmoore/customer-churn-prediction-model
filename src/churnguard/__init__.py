"""ChurnGuard: Telco Subscriber Churn & Retention ROI CLI Engine."""

from churnguard.data import generate_synthetic_telco_data, load_and_clean_telco_csv
from churnguard.modeling import ChurnEvaluationResult, train_and_evaluate_churn

__all__ = [
    "ChurnEvaluationResult",
    "generate_synthetic_telco_data",
    "load_and_clean_telco_csv",
    "train_and_evaluate_churn",
]
__version__ = "2.0.0"
