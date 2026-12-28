"""Config-driven training script with MLflow experiment tracking and quality gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import sys as _sys
from pathlib import Path as _Path

if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate_model
from src.preprocess import build_preprocessor, split_dataset


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_dvc_data_version(raw_data_path: str | Path) -> str:
    """Read the MD5 hash recorded in the dataset's .dvc pointer file."""
    dvc_file = Path(f"{raw_data_path}.dvc")
    if not dvc_file.exists():
        return "untracked"
    with open(dvc_file, "r", encoding="utf-8") as f:
        dvc_meta = yaml.safe_load(f)
    outs = dvc_meta.get("outs", []) if isinstance(dvc_meta, dict) else []
    if outs and isinstance(outs[0], dict) and "md5" in outs[0]:
        return str(outs[0]["md5"])
    return "unknown"


def build_classifier(model_type: str, params: dict[str, Any]) -> Any:
    """Instantiate a scikit-learn classifier from config."""
    if model_type == "logistic_regression":
        return LogisticRegression(**params)
    if model_type == "random_forest":
        return RandomForestClassifier(**params)
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(**params)
    raise ValueError(f"Unsupported model type: '{model_type}'")


def train(config_path: str | Path) -> tuple[Pipeline, dict[str, float]]:
    config = load_config(config_path)

    data_cfg = config["data"]
    model_cfg = config["model"]
    mlflow_cfg = config["mlflow"]
    output_cfg = config["output"]
    eval_cfg = config["evaluation"]

    raw_path = Path(data_cfg["raw_path"])
    df = pd.read_csv(raw_path)

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        target_col=data_cfg["target_column"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )

    preprocessor = build_preprocessor()
    classifier = build_classifier(model_cfg["type"], model_cfg["params"])
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    data_version = get_dvc_data_version(raw_path)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    run_name = mlflow_cfg.get("run_name", model_cfg["type"])
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("config_path", str(config_path))
        mlflow.log_param("model_type", model_cfg["type"])
        mlflow.log_param("test_size", data_cfg["test_size"])
        mlflow.log_param("random_state", data_cfg["random_state"])
        mlflow.log_param("data_version", data_version)
        for param_name, param_val in model_cfg["params"].items():
            mlflow.log_param(param_name, param_val)

        pipeline.fit(X_train, y_train)
        eval_results = evaluate_model(pipeline, X_test, y_test)
        metrics = eval_results["overall"]

        for metric_name, metric_val in metrics.items():
            mlflow.log_metric(metric_name, metric_val)

        mlflow.sklearn.log_model(pipeline, artifact_path="model")

    model_path = Path(output_cfg["model_path"])

    primary_metric = eval_cfg["primary_metric"]
    min_threshold = float(eval_cfg["min_performance_threshold"])
    primary_score = metrics[primary_metric]

    print(f"Run '{run_name}' ({model_cfg['type']}) finished | data_version={data_version}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    if primary_score < min_threshold:
        print(
            f"QUALITY GATE FAILED: {primary_metric}={primary_score:.4f} "
            f"< min_performance_threshold={min_threshold:.4f}. "
            f"Model not saved to {model_path}.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"QUALITY GATE PASSED: {primary_metric}={primary_score:.4f} "
        f">= {min_threshold:.4f}"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved model to {model_path}")
    return pipeline, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train student dropout classifier.")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to experiment YAML configuration.",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
