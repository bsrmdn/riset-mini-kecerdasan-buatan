"""Unit tests verifying anti-leakage splits, preprocessing, metrics, and determinism."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB

from diabetes_risk.config import ALL_FEATURES, SEEDS
from diabetes_risk.data import make_stratified_splits
from diabetes_risk.metrics import (
    evaluate_predictions,
    expected_calibration_error,
    tune_threshold_macro_f1,
)
from diabetes_risk.preprocessing import (
    ClinicalDiscretizer,
    bin_bmi_who,
    bin_health_days,
    build_continuous_scaler,
)


def _make_synthetic_df(n: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {}
    for col in ALL_FEATURES:
        if col == "BMI":
            data[col] = rng.uniform(15.0, 48.0, size=n)
        elif col in ("MentHlth", "PhysHlth"):
            data[col] = rng.integers(0, 31, size=n).astype(float)
        elif col == "GenHlth":
            data[col] = rng.integers(1, 6, size=n).astype(float)
        elif col == "Age":
            data[col] = rng.integers(1, 14, size=n).astype(float)
        elif col == "Education":
            data[col] = rng.integers(1, 7, size=n).astype(float)
        elif col == "Income":
            data[col] = rng.integers(1, 9, size=n).astype(float)
        else:
            data[col] = rng.integers(0, 2, size=n).astype(float)
    X = pd.DataFrame(data)
    logits = -2.2 + 0.9 * X["HighBP"] + 0.4 * X["GenHlth"] + 0.08 * (X["BMI"] - 28.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs).astype(np.int64)
    return X, y


def test_stratified_splits_disjoint_and_balanced() -> None:
    X, y = _make_synthetic_df(n=2000, seed=7)
    overall_rate = float(y.mean())
    for seed in SEEDS:
        tr, va, te = make_stratified_splits(X, y, seed=seed)
        assert len(tr) + len(va) + len(te) == len(X)
        assert len(set(tr).intersection(va)) == 0
        assert len(set(tr).intersection(te)) == 0
        assert len(set(va).intersection(te)) == 0
        assert len(tr) == pytest.approx(0.70 * len(X), abs=1)
        assert len(va) == pytest.approx(0.15 * len(X), abs=1)
        assert len(te) == pytest.approx(0.15 * len(X), abs=1)
        for idx in (tr, va, te):
            assert y[idx].mean() == pytest.approx(overall_rate, abs=0.005)


def test_who_bmi_and_health_day_bin_boundaries() -> None:
    bmi = np.array([12.0, 18.4, 18.5, 24.9, 25.0, 29.9, 30.0, 34.9, 35.0, 60.0])
    assert list(bin_bmi_who(bmi)) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]

    days = np.array([0.0, 1.0, 7.0, 8.0, 14.0, 15.0, 30.0])
    assert list(bin_health_days(days)) == [0, 1, 1, 2, 2, 3, 3]


def test_clinical_discretizer_train_only_and_unseen_handling() -> None:
    X, _ = _make_synthetic_df(n=500, seed=11)
    # Remove Age==13 from train to verify unseen handling at test time
    X_train = X[X["Age"] < 13].copy()
    X_test = pd.DataFrame([X.iloc[0].to_dict()])
    X_test.loc[:, "Age"] = 13.0
    X_test.loc[:, "BMI"] = 33.2

    disc = ClinicalDiscretizer().fit(X_train)
    assert len(disc.min_categories_) == len(ALL_FEATURES)

    Xt_tr = disc.transform(X_train)
    Xt_te = disc.transform(X_test)
    assert Xt_tr.dtype == np.int64
    assert Xt_te.dtype == np.int64
    assert not np.isnan(Xt_te).any()

    # Check CategoricalNB accepts transformed train and unseen-category test row
    y_tr = np.zeros(len(X_train), dtype=np.int64)
    y_tr[:50] = 1
    nb = CategoricalNB(min_categories=disc.min_categories_).fit(Xt_tr, y_tr)
    p = nb.predict_proba(Xt_te)[:, 1]
    assert np.all(np.isfinite(p)) and 0.0 <= p[0] <= 1.0


def test_expected_calibration_error_properties() -> None:
    # Perfectly calibrated predictions: each bin has empirical rate == predicted probability
    y_perf = np.array([0, 0, 0, 1] * 25 + [0, 1, 1, 1] * 25, dtype=float)
    p_perf = np.array([0.25] * 100 + [0.75] * 100, dtype=float)
    ece_perf, bins_df = expected_calibration_error(y_perf, p_perf, n_bins=10)
    assert ece_perf == pytest.approx(0.0, abs=1e-12)
    assert bins_df["count"].sum() == len(y_perf)

    # Completely overconfident wrong predictions -> ECE == 1.0
    y_bad = np.array([0, 0, 1, 1], dtype=float)
    p_bad = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)
    ece_bad, _ = expected_calibration_error(y_bad, p_bad, n_bins=10)
    assert ece_bad == pytest.approx(1.0, abs=1e-12)


def test_threshold_tuning_and_evaluate_predictions() -> None:
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    p = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.32, 0.40, 0.55, 0.80])
    tau, val_f1 = tune_threshold_macro_f1(y, p)
    assert 0.28 < tau <= 0.32
    assert val_f1 == pytest.approx(1.0)

    res = evaluate_predictions(y, p, threshold=tau)
    assert res["tn"] == 6 and res["tp"] == 4 and res["fp"] == 0 and res["fn"] == 0
    assert res["macro_f1"] == pytest.approx(1.0)
    assert 0.0 <= res["brier_score"] <= 1.0
    assert 0.0 <= res["ece"] <= 1.0


def test_end_to_end_determinism() -> None:
    X, y = _make_synthetic_df(n=800, seed=99)
    probs_runs = []
    for _ in range(2):
        tr, va, te = make_stratified_splits(X, y, seed=42)
        scaler = build_continuous_scaler().fit(X.iloc[tr].to_numpy(dtype=float))
        X_tr = scaler.transform(X.iloc[tr].to_numpy(dtype=float))
        X_te = scaler.transform(X.iloc[te].to_numpy(dtype=float))
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(X_tr, y[tr])
        probs_runs.append(clf.predict_proba(X_te)[:, 1])

    assert np.array_equal(probs_runs[0], probs_runs[1])
