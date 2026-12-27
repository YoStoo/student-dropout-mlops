"""Data validation and preprocessing utilities for student dropout prediction."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "Student_ID"
TARGET_COLUMN = "Dropout"

NUMERIC_FEATURES = [
    "Age",
    "Family_Income",
    "Study_Hours_per_Day",
    "Attendance_Rate",
    "Assignment_Delay_Days",
    "Travel_Time_Minutes",
    "Stress_Index",
    "GPA",
    "Semester_GPA",
    "CGPA",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Internet_Access",
    "Part_Time_Job",
    "Scholarship",
    "Semester",
    "Department",
    "Parental_Education",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXPECTED_COLUMNS = [ID_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]


def validate_dataframe(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    require_target: bool = True,
) -> None:
    """Validate input DataFrame structure and target values."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    required = list(FEATURE_COLUMNS)
    if require_target:
        required.append(target_col)

    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if require_target:
        if df[target_col].isna().any():
            raise ValueError(f"Target column '{target_col}' contains missing values.")
        unique_targets = set(df[target_col].unique())
        if not unique_targets.issubset({0, 1}):
            raise ValueError(
                f"Target column '{target_col}' must contain only binary values {{0, 1}}, "
                f"got {sorted(unique_targets)}."
            )


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    num_cols = numeric_cols if numeric_cols is not None else NUMERIC_FEATURES
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def split_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Validate and split a raw DataFrame without mutating the caller's copy."""
    validate_dataframe(df, target_col=target_col, require_target=True)
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    data = df.copy()
    X = data[FEATURE_COLUMNS].copy()
    y = data[target_col].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def preprocess_features(
    df: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> Tuple[pd.DataFrame, ColumnTransformer]:
    """Impute, scale, and one-hot encode feature columns without mutating input."""
    validate_dataframe(df, require_target=False)
    features = df[FEATURE_COLUMNS].copy()

    if preprocessor is None:
        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(features)
    else:
        transformed = preprocessor.transform(features)

    feature_names = list(preprocessor.get_feature_names_out())
    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=features.index,
    )
    return transformed_df, preprocessor
