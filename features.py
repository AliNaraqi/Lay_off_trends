from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from layoff_trends.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_LAYOFFS,
    TARGET_RISK,
)


def feature_columns() -> list[str]:
    return CATEGORICAL_FEATURES + NUMERIC_FEATURES


def prepare_xy(
    df: pd.DataFrame, target: str = TARGET_RISK
) -> tuple[pd.DataFrame, pd.Series]:
    if target not in (TARGET_RISK, TARGET_LAYOFFS):
        raise ValueError(f"target must be {TARGET_RISK!r} or {TARGET_LAYOFFS!r}")
    use = [c for c in feature_columns() if c in df.columns]
    X = df[use].copy()
    y = df[target].copy()
    return X, y


def temporal_train_test_mask(
    df: pd.DataFrame, cutoff_year: int = 2022
) -> tuple[np.ndarray, np.ndarray]:
    """Train on year <= cutoff, test on later years (no shuffle leakage across time)."""
    train = (df["year"] <= cutoff_year).to_numpy()
    test = (df["year"] > cutoff_year).to_numpy()
    return train, test


def make_risk_model_pipeline(
    n_estimators: int = 120,
    max_depth: int | None = 18,
    random_state: int = 42,
) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("prep", pre), ("model", model)])
