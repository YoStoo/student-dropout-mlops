"""Monitor production feature drift using Evidently DataDriftPreset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

import sys as _sys
from pathlib import Path as _Path

if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src.preprocess import FEATURE_COLUMNS, split_dataset


def simulate_production_data(
    X_test: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a deterministic simulated production batch with realistic semester drift.

    Simulates an economically strained midterm period where attendance drops,
    stress and assignment delays rise, study hours dip, and more students
    pick up part-time jobs.
    """
    rng = np.random.default_rng(random_state)
    prod = X_test.copy().reset_index(drop=True)

    prod["Attendance_Rate"] = (prod["Attendance_Rate"] - 12.0).clip(lower=0.0, upper=100.0)
    prod["Stress_Index"] = (prod["Stress_Index"] + 1.8).clip(lower=1.0, upper=10.0)
    prod["Study_Hours_per_Day"] = (prod["Study_Hours_per_Day"] - 1.1).clip(lower=0.5, upper=12.0)
    prod["Assignment_Delay_Days"] = (
        prod["Assignment_Delay_Days"] + rng.integers(1, 3, size=len(prod))
    ).clip(lower=0, upper=14)
    prod["Family_Income"] = (prod["Family_Income"] * 0.85).clip(lower=15000.0)

    # Shift part-time job prevalence upward to reflect financial pressure
    flip_mask = (prod["Part_Time_Job"] == "No") & (rng.random(len(prod)) < 0.35)
    prod.loc[flip_mask, "Part_Time_Job"] = "Yes"

    return prod


def run_drift_check(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    report_path: str | Path,
    drift_share_threshold: float = 0.25,
) -> dict:
    """Run Evidently DataDriftPreset across all features and save HTML report."""
    report = Report(metrics=[DataDriftPreset(drift_share=drift_share_threshold)])
    report.run(
        reference_data=reference_df[FEATURE_COLUMNS],
        current_data=current_df[FEATURE_COLUMNS],
    )

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_path))

    result = report.as_dict()
    dataset_drift = result["metrics"][0]["result"]
    drift_by_col = result["metrics"][1]["result"]["drift_by_columns"]

    drifted_features = []
    for col_name, col_stats in drift_by_col.items():
        if col_stats.get("drift_detected"):
            drifted_features.append(
                {
                    "feature": col_name,
                    "stattest": col_stats.get("stattest_name"),
                    "drift_score": float(col_stats.get("drift_score", 0.0)),
                }
            )

    return {
        "drift_share_threshold": float(dataset_drift["drift_share"]),
        "n_columns": int(dataset_drift["number_of_columns"]),
        "n_drifted": int(dataset_drift["number_of_drifted_columns"]),
        "drift_share": float(dataset_drift["share_of_drifted_columns"]),
        "dataset_drift_detected": bool(dataset_drift["dataset_drift"]),
        "drifted_features": drifted_features,
        "report_path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently data drift monitoring.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override max allowed drift share (0.0 - 1.0) before exiting non-zero.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override HTML report output path.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    mon_cfg = config["monitoring"]

    threshold = args.threshold if args.threshold is not None else float(mon_cfg["drift_share_threshold"])
    report_path = args.output if args.output is not None else mon_cfg["report_path"]

    df = pd.read_csv(data_cfg["raw_path"])
    X_train, X_test, _, _ = split_dataset(
        df,
        target_col=data_cfg["target_column"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )

    production_df = simulate_production_data(X_test, random_state=data_cfg["random_state"])
    summary = run_drift_check(
        X_train,
        production_df,
        report_path=report_path,
        drift_share_threshold=threshold,
    )

    print(
        f"Drift check complete: {summary['n_drifted']}/{summary['n_columns']} features drifted "
        f"(drift_share={summary['drift_share']:.2%}, threshold={threshold:.2%})"
    )
    if summary["drifted_features"]:
        print("Drifted features:")
        for item in summary["drifted_features"]:
            print(
                f"  - {item['feature']} ({item['stattest']}, score={item['drift_score']:.4f})"
            )
    else:
        print("No individual features showed statistically significant drift.")

    print(f"HTML report saved to {summary['report_path']}")

    if summary["drift_share"] > threshold:
        print(
            f"DRIFT ALERT: drift_share={summary['drift_share']:.2%} exceeds "
            f"threshold={threshold:.2%}.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Drift share is within acceptable bounds.")


if __name__ == "__main__":
    main()
