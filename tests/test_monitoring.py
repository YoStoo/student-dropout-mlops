"""Tests that drift monitoring uses the configured drift share threshold."""

from pathlib import Path

import pandas as pd
import yaml

from src.monitor_drift import run_drift_check, simulate_production_data
from src.preprocess import split_dataset

CONFIG_PATH = Path("configs/config.yaml")


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _reference_and_production(config: dict):
    data_cfg = config["data"]
    df = pd.read_csv(data_cfg["raw_path"])
    X_train, X_test, _, _ = split_dataset(
        df,
        target_col=data_cfg["target_column"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )
    return X_train, simulate_production_data(X_test, random_state=data_cfg["random_state"])


def test_drift_report_uses_configured_threshold(tmp_path):
    config = _load_config()
    threshold = float(config["monitoring"]["drift_share_threshold"])
    assert threshold == 0.25

    reference, production = _reference_and_production(config)
    report_path = tmp_path / "drift_report.html"
    summary = run_drift_check(
        reference,
        production,
        report_path=report_path,
        drift_share_threshold=threshold,
    )

    assert summary["drift_share_threshold"] == 0.25
    html = report_path.read_text(encoding="utf-8")
    assert "drift detection threshold is 0.25" in html
    assert "drift detection threshold is 0.5" not in html


def test_saved_drift_report_uses_configured_threshold():
    report_path = Path(_load_config()["monitoring"]["report_path"])
    assert report_path.exists(), "Run 'python src/monitor_drift.py' to generate the report."
    html = report_path.read_text(encoding="utf-8")
    assert "drift detection threshold is 0.25" in html
