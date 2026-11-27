"""Preprocessing, validation, and shared feature engineering utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DROP_COLS,
    NUMERIC_ALL_FEATURES,
    RAW_INPUT_COLUMNS,
    TARGET_COL,
    VALID_GENDERS,
    VALID_GEOGRAPHIES,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-informative/constant columns and compute the four domain features.

    This single function is used by EDA, model training (via ChurnFeatureEngineer),
    explainability, and the Streamlit dashboard so training and inference never drift.
    """
    out = df.copy()
    cols_to_drop = [c for c in [*DROP_COLS, TARGET_COL] if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    balance = pd.to_numeric(out["Balance"], errors="coerce").clip(lower=0.0)
    salary = pd.to_numeric(out["EstimatedSalary"], errors="coerce").clip(lower=0.0)
    num_products = pd.to_numeric(out["NumOfProducts"], errors="coerce")
    tenure = pd.to_numeric(out["Tenure"], errors="coerce").clip(lower=0.0)
    is_active = pd.to_numeric(out["IsActiveMember"], errors="coerce")
    age = pd.to_numeric(out["Age"], errors="coerce")

    # Guard against zero/tiny salaries and zero balances cleanly.
    out["BalanceSalaryRatio"] = np.where(balance <= 0.0, 0.0, balance / (salary + 1.0))
    out["ProductDensity"] = num_products / (tenure + 1.0)
    out["EngagementProduct"] = is_active * num_products
    out["AgeTenure"] = age * tenure
    return out


def validate_customer_input(data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize raw customer input(s) before inference."""
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Input must be a dictionary or pandas DataFrame.")

    missing_cols = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required customer fields: {', '.join(missing_cols)}")

    for idx, row in df.iterrows():
        if row["Geography"] not in VALID_GEOGRAPHIES:
            raise ValueError(
                f"Row {idx}: Geography must be one of {VALID_GEOGRAPHIES}, got {row['Geography']!r}."
            )
        if row["Gender"] not in VALID_GENDERS:
            raise ValueError(
                f"Row {idx}: Gender must be one of {VALID_GENDERS}, got {row['Gender']!r}."
            )

    numeric_checks = {
        "CreditScore": (300, 900),
        "Age": (18, 100),
        "Tenure": (0, 50),
        "Balance": (0.0, 1e8),
        "NumOfProducts": (1, 10),
        "HasCrCard": (0, 1),
        "IsActiveMember": (0, 1),
        "EstimatedSalary": (0.0, 1e8),
    }
    for col, (low, high) in numeric_checks.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            raise ValueError(f"Field '{col}' contains non-numeric or missing values.")
        if ((vals < low) | (vals > high)).any():
            raise ValueError(f"Field '{col}' must be between {low} and {high}.")
        df[col] = vals

    for int_col in ["CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember"]:
        df[int_col] = df[int_col].astype(int)
    for float_col in ["Balance", "EstimatedSalary"]:
        df[float_col] = df[float_col].astype(float)

    return df[RAW_INPUT_COLUMNS]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer wrapping `engineer_features`."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ChurnFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(CATEGORICAL_FEATURES + NUMERIC_ALL_FEATURES, dtype=object)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create a ColumnTransformer with OHE for categoricals and optional numeric scaling."""
    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", numeric_transformer, NUMERIC_ALL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(estimator: Any, scale_numeric: bool = False) -> Pipeline:
    """Assemble the leakage-free Pipeline from raw customer DataFrame to predictions."""
    return Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )
