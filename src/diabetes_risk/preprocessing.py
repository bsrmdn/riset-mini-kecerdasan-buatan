"""Anti-leakage preprocessing transformers for discrete and continuous models."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from .config import (
    ALL_FEATURES,
    BMI_BIN_EDGES,
    DAYS_BIN_EDGES,
    DISCRETE_FEATURES,
)


def bin_bmi_who(values: np.ndarray | pd.Series) -> np.ndarray:
    """Discretize BMI into 5 WHO categories: <18.5, [18.5,25), [25,30), [30,35), >=35."""
    arr = np.asarray(values, dtype=float)
    # right=False: 18.5 goes to bin 1, 25.0 to bin 2, 30.0 to bin 3, 35.0 to bin 4.
    return np.digitize(arr, bins=BMI_BIN_EDGES, right=False).astype(np.int64)


def bin_health_days(values: np.ndarray | pd.Series) -> np.ndarray:
    """Discretize MentHlth/PhysHlth into 4 clinical bins: 0, 1-7, 8-14, 15-30."""
    arr = np.asarray(values, dtype=float)
    # right=True: 0 -> 0, (0, 7] -> 1, (7, 14] -> 2, >14 -> 3.
    return np.digitize(arr, bins=DAYS_BIN_EDGES, right=True).astype(np.int64)


class ClinicalDiscretizer(BaseEstimator, TransformerMixin):
    """Fit-on-train clinical discretizer mapping all 21 features to ``0..K-1`` ints.

    Designed for both ``CategoricalNB`` (via ``min_categories_``) and downstream
    Bayesian Network structure/parameter learning in ``pgmpy``.
    """

    def __init__(self) -> None:
        self.feature_names_in_: list[str] = []
        self.category_maps_: dict[str, dict[float, int]] = {}
        self.fallback_category_: dict[str, int] = {}
        self.min_categories_: np.ndarray = np.array([], dtype=np.int64)

    def _transform_series_raw(self, col: str, series: pd.Series) -> np.ndarray:
        if col == "BMI":
            return bin_bmi_who(series)
        if col in ("MentHlth", "PhysHlth"):
            return bin_health_days(series)
        return series.to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y=None) -> "ClinicalDiscretizer":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(ALL_FEATURES))

        self.feature_names_in_ = list(X.columns)
        self.category_maps_ = {}
        self.fallback_category_ = {}
        min_cats: list[int] = []

        for col in self.feature_names_in_:
            if col == "BMI":
                n_cats = len(BMI_BIN_EDGES) + 1
                self.category_maps_[col] = {float(i): i for i in range(n_cats)}
                self.fallback_category_[col] = 0
                min_cats.append(n_cats)
            elif col in ("MentHlth", "PhysHlth"):
                n_cats = len(DAYS_BIN_EDGES) + 1
                self.category_maps_[col] = {float(i): i for i in range(n_cats)}
                self.fallback_category_[col] = 0
                min_cats.append(n_cats)
            elif col in DISCRETE_FEATURES or col not in ("BMI", "MentHlth", "PhysHlth"):
                vals = X[col].to_numpy(dtype=float)
                uniques = sorted(float(v) for v in np.unique(vals))
                mapping = {u: idx for idx, u in enumerate(uniques)}
                # Fallback unseen categories to the training mode (ties -> smallest value).
                counts = pd.Series(vals).value_counts()
                mode_val = float(sorted(counts[counts == counts.max()].index)[0])
                self.category_maps_[col] = mapping
                self.fallback_category_[col] = mapping[mode_val]
                min_cats.append(len(uniques))

        self.min_categories_ = np.asarray(min_cats, dtype=np.int64)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.feature_names_in_:
            raise RuntimeError("ClinicalDiscretizer must be fitted before transform().")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)

        out = np.empty((len(X), len(self.feature_names_in_)), dtype=np.int64)
        for j, col in enumerate(self.feature_names_in_):
            raw_vals = self._transform_series_raw(col, X[col])
            mapping = self.category_maps_[col]
            fallback = self.fallback_category_[col]
            if col in ("BMI", "MentHlth", "PhysHlth"):
                out[:, j] = raw_vals.astype(np.int64)
            else:
                # Vectorized exact lookup with safe fallback only for unseen values.
                mapped_series = pd.Series(raw_vals).map(mapping)
                if mapped_series.isna().any():
                    sorted_keys = np.asarray(sorted(mapping.keys()), dtype=float)
                    unseen_idx = np.flatnonzero(mapped_series.isna().to_numpy())
                    mapped_arr = mapped_series.fillna(fallback).to_numpy(dtype=np.int64)
                    for i in unseen_idx:
                        v = raw_vals[i]
                        if np.isfinite(v) and len(sorted_keys) > 0:
                            nearest_key = float(sorted_keys[np.argmin(np.abs(sorted_keys - v))])
                            mapped_arr[i] = mapping[nearest_key]
                        else:
                            mapped_arr[i] = fallback
                    out[:, j] = mapped_arr
                else:
                    out[:, j] = mapped_series.to_numpy(dtype=np.int64)
        return out


def build_continuous_scaler() -> StandardScaler:
    """Return a fresh StandardScaler instance to be fitted strictly on training data."""
    return StandardScaler()
