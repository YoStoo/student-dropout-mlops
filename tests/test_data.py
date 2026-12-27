"""Data validation tests against the tracked student dropout dataset."""

from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import EXPECTED_COLUMNS, TARGET_COLUMN

DATA_PATH = Path("data/raw/student_dropout.csv")


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    assert DATA_PATH.exists(), f"Dataset not found at {DATA_PATH}. Run 'dvc pull' first."
    return pd.read_csv(DATA_PATH)


def test_expected_columns_and_row_count(raw_df: pd.DataFrame):
    assert set(raw_df.columns) == set(EXPECTED_COLUMNS)
    assert len(raw_df) >= 1000


def test_target_column_is_binary_without_nulls(raw_df: pd.DataFrame):
    target = raw_df[TARGET_COLUMN]
    assert not target.isna().any()
    assert set(target.unique()) == {0, 1}


def test_numeric_feature_ranges(raw_df: pd.DataFrame):
    assert raw_df["Age"].between(15, 60).all()
    assert raw_df["Attendance_Rate"].between(0, 100).all()
    assert raw_df["GPA"].between(0.0, 4.0).all()
    assert raw_df["Semester_GPA"].between(0.0, 4.0).all()
    assert raw_df["CGPA"].between(0.0, 4.0).all()
    assert raw_df["Stress_Index"].dropna().between(1.0, 10.0).all()
    assert (raw_df["Family_Income"].dropna() > 0).all()
    assert (raw_df["Study_Hours_per_Day"].dropna() >= 0).all()


def test_categorical_values_are_valid(raw_df: pd.DataFrame):
    assert set(raw_df["Gender"].dropna().unique()).issubset({"Male", "Female"})
    assert set(raw_df["Internet_Access"].dropna().unique()).issubset({"Yes", "No"})
    assert set(raw_df["Part_Time_Job"].dropna().unique()).issubset({"Yes", "No"})
    assert set(raw_df["Scholarship"].dropna().unique()).issubset({"Yes", "No"})
    assert set(raw_df["Semester"].dropna().unique()).issubset(
        {"Year 1", "Year 2", "Year 3", "Year 4"}
    )
    assert set(raw_df["Department"].dropna().unique()).issubset(
        {"Arts", "Business", "CS", "Engineering", "Science"}
    )
