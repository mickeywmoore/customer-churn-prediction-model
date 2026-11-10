"""Unit and CLI integration tests for the ChurnGuard Telco churn engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd

from churnguard.cli import main
from churnguard.data import generate_synthetic_telco_data, sanitize_telco_dataframe
from churnguard.modeling import train_and_evaluate_churn


class TestChurnGuardEngine(unittest.TestCase):
    def test_whitespace_total_charges_sanitization(self) -> None:
        raw = pd.DataFrame(
            {
                "customerID": ["A1", "A2", "A3"],
                "tenure": [0, 12, 24],
                "MonthlyCharges": [50.0, 65.0, 80.0],
                "TotalCharges": [" ", "780.0", "1920.5"],
                "Churn": ["No", "Yes", "No"],
            }
        )
        cleaned = sanitize_telco_dataframe(raw)
        self.assertNotIn("customerID", cleaned.columns)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["Churn"].tolist(), [1, 0])

    def test_leakage_free_training_and_auc(self) -> None:
        df = generate_synthetic_telco_data(n_subscribers=800, seed=19)
        res = train_and_evaluate_churn(df, algorithm="logistic", seed=19)
        self.assertGreater(res.roc_auc, 0.70)
        self.assertTrue(0.20 <= res.optimal_threshold <= 0.80)

    def test_cli_compare_and_artifact_serialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "metrics.json"
            model_path = Path(tmpdir) / "winner.joblib"
            code = main(
                [
                    "evaluate",
                    "--subscribers",
                    "600",
                    "--model",
                    "compare",
                    "--output-json",
                    str(report_path),
                    "--save-model",
                    str(model_path),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(report_path.exists())
            self.assertTrue(model_path.exists())
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["benchmarks"]), 2)


if __name__ == "__main__":
    unittest.main()
