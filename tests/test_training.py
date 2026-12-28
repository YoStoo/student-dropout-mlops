"""Tests for per-experiment model saving and the training quality gate."""

import shutil
from pathlib import Path

import pytest
import yaml

from src.train import train

CONFIG_DIR = Path("configs")
EXPERIMENT_CONFIGS = sorted(CONFIG_DIR.glob("exp*.yaml"))


def _write_config(tmp_path: Path, source: Path, model_path: Path, threshold: float | None = None) -> Path:
    with open(source, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    config["output"]["model_path"] = str(model_path)
    if threshold is not None:
        config["evaluation"]["min_performance_threshold"] = threshold

    config_path = tmp_path / source.name
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)
    return config_path


def test_experiment_configs_use_distinct_model_paths():
    paths = []
    for cfg_path in [CONFIG_DIR / "config.yaml", *EXPERIMENT_CONFIGS]:
        with open(cfg_path, "r", encoding="utf-8") as f:
            paths.append(yaml.safe_load(f)["output"]["model_path"])

    assert len(EXPERIMENT_CONFIGS) >= 2
    assert len(set(paths)) == len(paths), f"Configs share model paths: {paths}"


def test_different_experiments_save_distinct_models_without_overwriting(tmp_path):
    saved = {}
    for cfg_path in EXPERIMENT_CONFIGS:
        with open(cfg_path, "r", encoding="utf-8") as f:
            model_name = Path(yaml.safe_load(f)["output"]["model_path"]).name
        model_path = tmp_path / "models" / model_name
        train(_write_config(tmp_path, cfg_path, model_path))
        assert model_path.exists(), f"{cfg_path.name} did not save {model_path}"
        saved[cfg_path.name] = model_path

    assert len(set(saved.values())) == len(EXPERIMENT_CONFIGS)
    for model_path in saved.values():
        assert model_path.stat().st_size > 0

    contents = {name: path.read_bytes() for name, path in saved.items()}
    assert contents["exp3_rf_shallow.yaml"] != contents["exp5_gboost.yaml"]


def test_model_is_not_saved_when_quality_gate_fails(tmp_path):
    model_path = tmp_path / "models" / "rejected_model.joblib"
    config_path = _write_config(tmp_path, CONFIG_DIR / "config.yaml", model_path, threshold=1.01)

    with pytest.raises(SystemExit) as exc_info:
        train(config_path)

    assert exc_info.value.code == 1
    assert not model_path.exists()


def test_failed_quality_gate_keeps_previously_saved_model(tmp_path):
    model_path = tmp_path / "models" / "existing_model.joblib"
    model_path.parent.mkdir(parents=True)
    shutil.copyfile(CONFIG_DIR / "config.yaml", model_path)
    original = model_path.read_bytes()

    config_path = _write_config(tmp_path, CONFIG_DIR / "config.yaml", model_path, threshold=1.01)
    with pytest.raises(SystemExit):
        train(config_path)

    assert model_path.read_bytes() == original


def test_model_is_saved_when_quality_gate_passes(tmp_path):
    model_path = tmp_path / "models" / "accepted_model.joblib"
    config_path = _write_config(tmp_path, CONFIG_DIR / "config.yaml", model_path)

    _, metrics = train(config_path)

    assert metrics["roc_auc"] >= 0.75
    assert model_path.exists()
