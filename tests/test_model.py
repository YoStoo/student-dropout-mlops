"""Model behavior and minimum performance tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate_model
from src.preprocess import build_preprocessor, split_dataset
from src.train import build_classifier

CONFIG_PATH = Path("configs/config.yaml")


@pytest.fixture(scope="module")
def trained_artifacts():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config["data"]["raw_path"])
    X_train, X_test, y_train, y_test = split_dataset(
        df,
        target_col=config["data"]["target_column"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                build_classifier(config["model"]["type"], config["model"]["params"]),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test, config


def test_predictions_have_expected_shape_and_binary_type(trained_artifacts):
    model, X_test, _, _ = trained_artifacts
    preds = model.predict(X_test)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(X_test),)
    assert np.issubdtype(preds.dtype, np.integer)
    assert set(np.unique(preds)).issubset({0, 1})


def test_predict_proba_shape_and_bounds(trained_artifacts):
    model, X_test, _, _ = trained_artifacts
    probs = model.predict_proba(X_test)

    assert probs.shape == (len(X_test), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_model_meets_minimum_performance_threshold(trained_artifacts):
    model, X_test, y_test, config = trained_artifacts
    results = evaluate_model(model, X_test, y_test)
    overall = results["overall"]

    primary_metric = config["evaluation"]["primary_metric"]
    min_threshold = float(config["evaluation"]["min_performance_threshold"])

    assert overall[primary_metric] >= min_threshold, (
        f"Expected {primary_metric} >= {min_threshold}, got {overall[primary_metric]:.4f}"
    )
