"""Leakage-free Scikit-learn preprocessing pipelines, threshold tuning, and ROI evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnguard.data import TARGET_COLUMN


@dataclass
class ChurnEvaluationResult:
    """Holdout classification metrics and business retention ROI simulation."""

    algorithm: str
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    optimal_threshold: float
    targeted_customers: int
    estimated_saved_churners: int
    net_retention_roi_usd: float
    pipeline: Pipeline


def build_churn_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    algorithm: str = "logistic",
    seed: int = 42,
) -> Pipeline:
    """Construct a leakage-safe ColumnTransformer + Classifier pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    if algorithm == "logistic":
        clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    elif algorithm == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_depth=5, random_state=seed
        )
    else:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'logistic' or 'gbdt'.")

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def find_roi_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ltv_saved_per_retained: float = 450.0,
    retention_success_rate: float = 0.35,
    campaign_cost_per_contact: float = 35.0,
) -> tuple[float, float, int, int]:
    """Sweep probability thresholds to maximize expected net retention campaign ROI."""
    best_threshold = 0.50
    best_net_roi = float("-inf")
    best_targeted = 0
    best_saved = 0

    for thresh in np.linspace(0.20, 0.80, 61):
        flagged = y_prob >= thresh
        n_targeted = int(flagged.sum())
        true_positives = int(((flagged) & (y_true == 1)).sum())
        expected_saved = round(true_positives * retention_success_rate)
        gross_value = true_positives * retention_success_rate * ltv_saved_per_retained
        campaign_cost = n_targeted * campaign_cost_per_contact
        net_roi = gross_value - campaign_cost

        if net_roi > best_net_roi:
            best_net_roi = float(net_roi)
            best_threshold = round(float(thresh), 2)
            best_targeted = n_targeted
            best_saved = int(expected_saved)

    return best_threshold, round(best_net_roi, 2), best_targeted, best_saved


def train_and_evaluate_churn(
    df: pd.DataFrame,
    algorithm: str = "logistic",
    test_size: float = 0.20,
    seed: int = 42,
) -> ChurnEvaluationResult:
    """Split dataset with stratification, fit pipeline, and compute ROC-AUC + ROI metrics."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset must include '{TARGET_COLUMN}' column.")

    feature_df = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    numeric_cols = feature_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

    x_train, x_test, y_train, y_test = train_test_split(
        feature_df, y, test_size=test_size, stratify=y, random_state=seed
    )

    pipeline = build_churn_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        algorithm=algorithm,
        seed=seed,
    )
    pipeline.fit(x_train, y_train)

    y_prob = pipeline.predict_proba(x_test)[:, 1]
    opt_thresh, net_roi, n_targeted, n_saved = find_roi_optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= opt_thresh).astype(int)

    return ChurnEvaluationResult(
        algorithm=algorithm,
        roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
        accuracy=round(float(accuracy_score(y_test, y_pred)), 4),
        precision=round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        optimal_threshold=opt_thresh,
        targeted_customers=n_targeted,
        estimated_saved_churners=n_saved,
        net_retention_roi_usd=net_roi,
        pipeline=pipeline,
    )
