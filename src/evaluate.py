"""Model evaluation and subgroup performance utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import sys as _sys
from pathlib import Path as _Path

if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src.preprocess import split_dataset


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute core binary classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def evaluate_subgroups(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    subgroup_col: str = "Department",
) -> dict[str, dict[str, float]]:
    """Break down accuracy and F1 across slices of a categorical column."""
    if subgroup_col not in X_test.columns:
        return {}

    breakdown: dict[str, dict[str, float]] = {}
    for group_val, idx in X_test.groupby(subgroup_col).groups.items():
        mask = X_test.index.isin(idx)
        y_t = y_true[mask]
        y_p = y_pred[mask]
        breakdown[str(group_val)] = {
            "count": int(len(y_t)),
            "dropout_rate": float(y_t.mean()),
            "accuracy": float(accuracy_score(y_t, y_p)),
            "f1": float(f1_score(y_t, y_p, zero_division=0)),
        }
    return breakdown


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    subgroup_col: str = "Department",
) -> dict[str, Any]:
    """Run predictions and return overall + subgroup metrics."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )
    overall = compute_classification_metrics(y_test, y_pred, y_prob)
    subgroups = evaluate_subgroups(X_test, y_test, y_pred, subgroup_col=subgroup_col)
    return {"overall": overall, "subgroups": subgroups}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved dropout model.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_path = Path(config["data"]["raw_path"])
    model_path = Path(config["output"]["model_path"])

    df = pd.read_csv(data_path)
    _, X_test, _, y_test = split_dataset(
        df,
        target_col=config["data"]["target_column"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
    )
    model = joblib.load(model_path)
    results = evaluate_model(model, X_test, y_test)

    print("Overall metrics:")
    for k, v in results["overall"].items():
        print(f"  {k}: {v:.4f}")

    print("\nSubgroup breakdown (Department):")
    for grp, stats in sorted(results["subgroups"].items()):
        print(
            f"  {grp:12s} | n={stats['count']:4d} | "
            f"dropout_rate={stats['dropout_rate']:.3f} | "
            f"acc={stats['accuracy']:.4f} | f1={stats['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
