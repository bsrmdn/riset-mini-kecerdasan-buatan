"""Dataset loading, schema validation, and stratified split utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    ALL_FEATURES,
    DATASET_PATH,
    EXPECTED_COLS,
    EXPECTED_ROWS,
    TARGET_BINARY,
    TARGET_RAW,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def load_dataset(
    csv_path: Path | str = DATASET_PATH,
    validate_expected_shape: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the BRFSS 2015 dataset and construct the binary screening target.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix containing all 21 health indicators in canonical order.
    y_binary : pd.Series
        Binary target ``Diabetes_binary = (Diabetes_012 > 0)`` as int64.
    y_raw : pd.Series
        Original 3-class target ``Diabetes_012`` (0, 1, 2) as int64.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place diabetes_012_health_indicators_BRFSS2015.csv "
            "inside dataset/ before running the pipeline."
        )

    df = pd.read_csv(path)
    if validate_expected_shape and df.shape != (EXPECTED_ROWS, EXPECTED_COLS):
        raise ValueError(
            f"Unexpected dataset shape {df.shape}; expected {(EXPECTED_ROWS, EXPECTED_COLS)}."
        )

    expected_columns = (TARGET_RAW,) + ALL_FEATURES
    missing_cols = [c for c in expected_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    null_total = int(df.isna().sum().sum())
    if null_total != 0:
        raise ValueError(f"Expected zero missing values, found {null_total}.")

    y_raw = df[TARGET_RAW].astype(np.int64).copy()
    if not set(y_raw.unique()).issubset({0, 1, 2}):
        raise ValueError(f"Unexpected values in {TARGET_RAW}: {sorted(y_raw.unique())}")

    y_binary = (y_raw > 0).astype(np.int64)
    y_binary.name = TARGET_BINARY

    X = df.loc[:, list(ALL_FEATURES)].copy()
    return X, y_binary, y_raw


def make_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    seed: int,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create disjoint stratified train/validation/test index arrays."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}.")

    indices = np.arange(len(X))
    y_arr = np.asarray(y)

    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        stratify=y_arr,
        random_state=seed,
    )

    test_share_of_temp = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_share_of_temp,
        stratify=y_arr[temp_idx],
        random_state=seed,
    )

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)
