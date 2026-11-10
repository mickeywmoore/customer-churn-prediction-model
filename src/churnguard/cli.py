"""Command-line interface for ChurnGuard model training, comparison, and ROI export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib

from churnguard.data import generate_synthetic_telco_data, load_and_clean_telco_csv
from churnguard.modeling import train_and_evaluate_churn


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churnguard",
        description="Telco subscriber churn modeling, threshold optimization, and retention ROI CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench_cmd = subparsers.add_parser(
        "evaluate",
        help="Train and benchmark Logistic Regression and Gradient Boosted Decision Trees.",
    )
    bench_cmd.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional path to external Telco CSV dataset (defaults to synthetic cohort generator).",
    )
    bench_cmd.add_argument(
        "--subscribers",
        type=int,
        default=3_000,
        help="Synthetic subscriber count when --csv is omitted (default: 3000).",
    )
    bench_cmd.add_argument(
        "--model",
        choices=["logistic", "gbdt", "compare"],
        default="compare",
        help="Model architecture to evaluate or 'compare' to benchmark both (default: compare).",
    )
    bench_cmd.add_argument(
        "--save-model",
        type=str,
        default="",
        help="Optional path to serialize the winning Scikit-learn Pipeline via joblib.",
    )
    bench_cmd.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to export holdout metrics and ROI simulation as JSON.",
    )
    bench_cmd.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible splits."
    )
    return parser


def run_evaluate(args: argparse.Namespace) -> int:
    df = (
        load_and_clean_telco_csv(args.csv)
        if args.csv
        else generate_synthetic_telco_data(n_subscribers=args.subscribers, seed=args.seed)
    )
    algorithms = ["logistic", "gbdt"] if args.model == "compare" else [args.model]

    results = [
        train_and_evaluate_churn(df, algorithm=algo, seed=args.seed) for algo in algorithms
    ]
    winner = max(results, key=lambda r: r.net_retention_roi_usd)

    print("=== ChurnGuard Subscriber Retention Benchmark ===")
    print(
        f"Active Subscribers  : {len(df)} | Baseline Churn Rate: {df['Churn'].mean() * 100:.2f}%"
    )
    for res in results:
        print(f"\n--- Model: {res.algorithm.upper()} ---")
        print(f"Holdout ROC-AUC     : {res.roc_auc:.4f}")
        print(
            f"Precision / Recall  : {res.precision:.4f} / {res.recall:.4f} (F1: {res.f1:.4f}, Acc: {res.accuracy:.4f})"
        )
        print(
            f"Optimal Cutoff      : p >= {res.optimal_threshold:.2f} ({res.targeted_customers} outreach targets)"
        )
        print(
            f"Net Retention ROI   : ${res.net_retention_roi_usd:,.2f} (~{res.estimated_saved_churners} retained subscribers)"
        )

    if args.save_model:
        model_path = Path(args.save_model)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(winner.pipeline, model_path)
        print(f"\nSaved winning pipeline ({winner.algorithm}) -> {model_path}")

    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "subscribers_evaluated": len(df),
            "baseline_churn_rate": round(float(df["Churn"].mean()), 4),
            "winning_model": winner.algorithm,
            "benchmarks": [
                {
                    "algorithm": r.algorithm,
                    "roc_auc": r.roc_auc,
                    "accuracy": r.accuracy,
                    "precision": r.precision,
                    "recall": r.recall,
                    "f1": r.f1,
                    "optimal_threshold": r.optimal_threshold,
                    "targeted_customers": r.targeted_customers,
                    "estimated_saved_churners": r.estimated_saved_churners,
                    "net_retention_roi_usd": r.net_retention_roi_usd,
                }
                for r in results
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON benchmark report -> {json_path}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        return run_evaluate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
