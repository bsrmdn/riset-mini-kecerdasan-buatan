"""Evaluation metrics: discrimination, binary calibration (ECE/Brier), and tuning."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import ECE_N_BINS


def expected_calibration_error(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = ECE_N_BINS,
) -> tuple[float, pd.DataFrame]:
    """Compute uniform-bin positive-class Expected Calibration Error (ECE).

    Formula:
        ECE = sum_{m=1}^{M} (|B_m| / n) * |mean_y(B_m) - mean_prob(B_m)|

    Consistent with binary Brier Score and ``sklearn.calibration.calibration_curve``.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and y_prob must have identical non-zero length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Include p == 1.0 in the last bin.
    bin_ids = np.minimum(np.digitize(p, edges, right=False) - 1, n_bins - 1)
    bin_ids = np.maximum(bin_ids, 0)

    n = float(len(y))
    ece = 0.0
    rows: list[dict[str, float | int]] = []
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        lower, upper = float(edges[b]), float(edges[b + 1])
        if count > 0:
            mean_prob = float(p[mask].mean())
            pos_rate = float(y[mask].mean())
            gap = abs(pos_rate - mean_prob)
            ece += (count / n) * gap
        else:
            mean_prob = np.nan
            pos_rate = np.nan
            gap = np.nan
        rows.append(
            {
                "bin": b,
                "bin_lower": lower,
                "bin_upper": upper,
                "count": count,
                "fraction": count / n,
                "mean_prob": mean_prob,
                "pos_rate": pos_rate,
                "abs_gap": gap,
            }
        )

    return float(ece), pd.DataFrame(rows)


def tune_threshold_macro_f1(
    y_val: np.ndarray | pd.Series,
    prob_val: np.ndarray | pd.Series,
    low: float = 0.05,
    high: float = 0.95,
    step: float = 0.005,
) -> tuple[float, float]:
    """Grid-search decision threshold on the validation set to maximize Macro-F1."""
    y = np.asarray(y_val, dtype=np.int64)
    p = np.asarray(prob_val, dtype=float)
    thresholds = np.round(np.arange(low, high + step / 2.0, step), 6)

    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        pred = (p >= t).astype(np.int64)
        score = f1_score(y, pred, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)

    return best_t, best_f1


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.50,
    n_bins: int = ECE_N_BINS,
) -> dict[str, float | int]:
    """Evaluate classification discrimination and calibration metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    pred = (p >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ece, _ = expected_calibration_error(y, p, n_bins=n_bins)

    return {
        "threshold": float(threshold),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "pos_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_pos": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "brier_score": float(brier_score_loss(y, p)),
        "ece": float(ece),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def summarize_results(
    df_per_seed: pd.DataFrame,
    group_cols: tuple[str, ...] = ("model", "threshold_mode"),
) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean, std, and formatted ``mean ± std``."""
    metric_cols = [
        "threshold",
        "macro_f1",
        "pos_f1",
        "pr_auc",
        "roc_auc",
        "recall_pos",
        "precision_pos",
        "accuracy",
        "brier_score",
        "ece",
        "train_time_sec",
        "infer_time_sec",
    ]
    available = [c for c in metric_cols if c in df_per_seed.columns]

    rows: list[dict[str, object]] = []
    for keys, grp in df_per_seed.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(grp))
        for col in available:
            vals = grp[col].to_numpy(dtype=float)
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_mean"] = mean_v
            row[f"{col}_std"] = std_v
            if col.endswith("_sec"):
                row[f"{col}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
            else:
                row[f"{col}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
        rows.append(row)

    return pd.DataFrame(rows)
