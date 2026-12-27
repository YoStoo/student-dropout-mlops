"""Compare MLflow experiment runs and identify the best-performing model."""

from __future__ import annotations

import argparse

import mlflow
import yaml


def compare_experiments(
    tracking_uri: str,
    experiment_name: str,
    primary_metric: str,
) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{primary_metric} DESC"],
    )

    if runs.empty:
        print(f"No runs found in experiment '{experiment_name}'.")
        return

    display_cols = [
        ("tags.mlflow.runName", "run_name"),
        ("params.model_type", "model_type"),
        ("metrics.roc_auc", "roc_auc"),
        ("metrics.f1", "f1"),
        ("metrics.accuracy", "accuracy"),
        ("metrics.precision", "precision"),
        ("metrics.recall", "recall"),
        ("params.data_version", "data_version"),
    ]

    summary = runs[[c for c, _ in display_cols if c in runs.columns]].copy()
    summary.columns = [alias for c, alias in display_cols if c in runs.columns]

    print(f"Experiment: {experiment_name} ({len(summary)} runs, sorted by {primary_metric})")
    print("-" * 100)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("-" * 100)

    best = runs.iloc[0]
    best_name = best.get("tags.mlflow.runName", best["run_id"])
    best_score = best[f"metrics.{primary_metric}"]
    print(
        f"Best run: {best_name} | run_id={best['run_id']} | "
        f"{primary_metric}={best_score:.4f} | model_type={best.get('params.model_type')}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare logged MLflow runs.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    compare_experiments(
        tracking_uri=config["mlflow"]["tracking_uri"],
        experiment_name=config["mlflow"]["experiment_name"],
        primary_metric=config["evaluation"]["primary_metric"],
    )


if __name__ == "__main__":
    main()
