"""Unit tests for data validation and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    preprocess_features,
    split_dataset,
    validate_dataframe,
)


def _sample_df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "Student_ID": np.arange(1, n + 1),
            "Age": rng.uniform(18, 25, size=n),
            "Gender": rng.choice(["Male", "Female"], size=n),
            "Family_Income": rng.uniform(25000, 90000, size=n),
            "Internet_Access": rng.choice(["Yes", "No"], size=n),
            "Study_Hours_per_Day": rng.uniform(1.0, 6.0, size=n),
            "Attendance_Rate": rng.uniform(55.0, 98.0, size=n),
            "Assignment_Delay_Days": rng.integers(0, 6, size=n),
            "Travel_Time_Minutes": rng.uniform(10.0, 50.0, size=n),
            "Part_Time_Job": rng.choice(["Yes", "No"], size=n),
            "Scholarship": rng.choice(["Yes", "No"], size=n),
            "Stress_Index": rng.uniform(2.0, 9.0, size=n),
            "GPA": rng.uniform(1.0, 4.0, size=n),
            "Semester_GPA": rng.uniform(1.0, 4.0, size=n),
            "CGPA": rng.uniform(1.0, 4.0, size=n),
            "Semester": rng.choice(["Year 1", "Year 2", "Year 3", "Year 4"], size=n),
            "Department": rng.choice(["CS", "Arts", "Business", "Engineering", "Science"], size=n),
            "Parental_Education": rng.choice(["High School", "Bachelor", "Master", "PhD"], size=n),
            "Dropout": np.array([0, 1] * (n // 2)),
        }
    )


def test_numeric_missing_values_imputed():
    df = _sample_df()
    df.loc[[0, 3, 7], "Family_Income"] = np.nan
    df.loc[[1, 5], "Stress_Index"] = np.nan

    transformed, _ = preprocess_features(df)
    assert not transformed.isna().any().any()
    assert len(transformed) == len(df)


def test_categorical_missing_values_imputed():
    df = _sample_df()
    df.loc[[0, 2, 4], "Parental_Education"] = np.nan
    df.loc[[1], "Department"] = np.nan

    transformed, _ = preprocess_features(df)
    assert not transformed.isna().any().any()


def test_categorical_features_are_one_hot_encoded():
    df = _sample_df()
    transformed, _ = preprocess_features(df)

    # All transformed columns should be numeric
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in transformed.dtypes)
    # One-hot encoding expands total columns beyond the raw feature count
    assert transformed.shape[1] > len(FEATURE_COLUMNS)
    # Encoded categorical columns should exist with cat__ prefix
    cat_encoded = [c for c in transformed.columns if c.startswith("cat__")]
    assert len(cat_encoded) >= len(CATEGORICAL_FEATURES)


def test_preprocess_does_not_mutate_original_dataframe():
    df = _sample_df()
    df.loc[[0, 2], "Study_Hours_per_Day"] = np.nan
    df.loc[[1, 3], "Parental_Education"] = np.nan
    original_copy = df.copy(deep=True)

    _ = preprocess_features(df)
    _ = split_dataset(df, test_size=0.25, random_state=42)

    pd.testing.assert_frame_equal(df, original_copy)


def test_raises_on_empty_dataframe():
    empty_df = pd.DataFrame(columns=FEATURE_COLUMNS + ["Dropout"])
    with pytest.raises(ValueError, match="empty"):
        validate_dataframe(empty_df)


def test_raises_on_missing_required_columns():
    df = _sample_df().drop(columns=["Attendance_Rate", "Department"])
    with pytest.raises(ValueError, match="Missing required columns"):
        preprocess_features(df)


def test_raises_on_invalid_target_values():
    df = _sample_df()
    df.loc[0, "Dropout"] = 2
    with pytest.raises(ValueError, match="binary values"):
        split_dataset(df)
