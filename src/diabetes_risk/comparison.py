"""Unified cross-paradigm comparison, paired statistical tests, and publication plots."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import CategoricalNB

from .config import (
    BASELINE_OUTPUT_DIR,
    BN_OUTPUT_DIR,
    COMPARISON_OUTPUT_DIR,
    DATASET_PATH,
    ECE_N_BINS,
    FIGURES_DIR,
    MLP_OUTPUT_DIR,
    SEEDS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .data import load_dataset, make_stratified_splits
from .metrics import expected_calibration_error, summarize_results
from .preprocessing import ClinicalDiscretizer, build_continuous_scaler

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)

CANONICAL_MODEL_ORDER: tuple[str, ...] = (
    "CategoricalNB",
    "GaussianNB",
    "LogisticRegression",
    "LogisticRegression (balanced)",
    "BayesianNetwork",
    "MLP (PyTorch)",
    "MLP + Temp. Scaling",
    "MLP (pos_weight)",
    "MLP (pos_weight) + Temp. Scaling",
)

STAT_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("BayesianNetwork", "CategoricalNB"),
    ("MLP + Temp. Scaling", "LogisticRegression"),
    ("MLP + Temp. Scaling", "BayesianNetwork"),
    ("MLP + Temp. Scaling", "MLP (PyTorch)"),
    ("MLP (pos_weight) + Temp. Scaling", "MLP (pos_weight)"),
    ("MLP (pos_weight) + Temp. Scaling", "MLP + Temp. Scaling"),
)

STAT_METRICS: tuple[tuple[str, str], ...] = (
    ("macro_f1", "val_tuned_f1"),
    ("pr_auc", "default_0.50"),
    ("roc_auc", "default_0.50"),
    ("recall_pos", "val_tuned_f1"),
    ("brier_score", "default_0.50"),
    ("ece", "default_0.50"),
)

# Exact 14 primary hypotheses reported in Paper Table III.
PRIMARY_TABLE3_HYPOTHESES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("BayesianNetwork", "CategoricalNB", "macro_f1"),
        ("BayesianNetwork", "CategoricalNB", "pr_auc"),
        ("BayesianNetwork", "CategoricalNB", "brier_score"),
        ("BayesianNetwork", "CategoricalNB", "ece"),
        ("MLP + Temp. Scaling", "LogisticRegression", "macro_f1"),
        ("MLP + Temp. Scaling", "LogisticRegression", "pr_auc"),
        ("MLP + Temp. Scaling", "LogisticRegression", "roc_auc"),
        ("MLP + Temp. Scaling", "LogisticRegression", "ece"),
        ("MLP + Temp. Scaling", "BayesianNetwork", "macro_f1"),
        ("MLP + Temp. Scaling", "BayesianNetwork", "pr_auc"),
        ("MLP + Temp. Scaling", "BayesianNetwork", "roc_auc"),
        ("MLP + Temp. Scaling", "BayesianNetwork", "ece"),
        ("MLP + Temp. Scaling", "MLP (PyTorch)", "ece"),
        ("MLP (pos_weight) + Temp. Scaling", "MLP (pos_weight)", "ece"),
    }
)

DEFAULT_ECE_TOST_MARGIN: float = 0.005

PALETTE: dict[str, str] = {
    "CategoricalNB": "#56B4E9",
    "GaussianNB": "#999999",
    "LogisticRegression": "#009E73",
    "LogisticRegression (balanced)": "#CC79A7",
    "BayesianNetwork": "#0072B2",
    "MLP (PyTorch)": "#E69F00",
    "MLP + Temp. Scaling": "#D55E00",
    "MLP (pos_weight)": "#8C564B",
    "MLP (pos_weight) + Temp. Scaling": "#C44E52",
}


def holm_bonferroni(pvalues: np.ndarray) -> np.ndarray:
    """Compute step-down Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p[idx]))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def tost_equivalence_paired(diff: np.ndarray, margin: float) -> tuple[float, float, float]:
    """Two one-sided paired t-tests (TOST) for equivalence within [-margin, +margin].

    Returns ``(p_tost, ci90_low, ci90_high)``.
    """
    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    if n < 2 or margin <= 0.0:
        return np.nan, np.nan, np.nan
    mean_d = float(d.mean())
    std_d = float(d.std(ddof=1))
    se = std_d / np.sqrt(n)
    df = n - 1
    if se == 0.0:
        p_tost = 0.0 if abs(mean_d) < margin else 1.0
        return float(p_tost), mean_d, mean_d
    t_low = (mean_d - (-margin)) / se
    t_high = (margin - mean_d) / se
    p_low = float(1.0 - stats.t.cdf(t_low, df=df))
    p_high = float(1.0 - stats.t.cdf(t_high, df=df))
    p_tost = max(p_low, p_high)
    t_crit90 = float(stats.t.ppf(0.95, df=df))
    return float(p_tost), mean_d - t_crit90 * se, mean_d + t_crit90 * se


def paired_statistical_comparison(
    df_all: pd.DataFrame,
    comparisons: tuple[tuple[str, str], ...] = STAT_COMPARISONS,
    metrics: tuple[tuple[str, str], ...] = STAT_METRICS,
    ece_tost_margin: float = DEFAULT_ECE_TOST_MARGIN,
) -> pd.DataFrame:
    """Compute paired t-test, Wilcoxon, 95% CI, Holm-Bonferroni, TOST, and Cohen's d_z."""
    rows: list[dict[str, object]] = []
    for model_a, model_b in comparisons:
        for metric, mode in metrics:
            sub_a = (
                df_all[(df_all["model"] == model_a) & (df_all["threshold_mode"] == mode)]
                .sort_values("seed")
            )
            sub_b = (
                df_all[(df_all["model"] == model_b) & (df_all["threshold_mode"] == mode)]
                .sort_values("seed")
            )
            if list(sub_a["seed"]) != list(sub_b["seed"]):
                raise ValueError(f"Seed mismatch between {model_a} and {model_b} for {metric}.")

            a = sub_a[metric].to_numpy(dtype=np.float64)
            b = sub_b[metric].to_numpy(dtype=np.float64)
            diff = a - b
            n = len(a)
            mean_diff = float(diff.mean())
            std_diff = float(diff.std(ddof=1)) if n > 1 else 0.0
            se = std_diff / np.sqrt(n) if n > 1 else 0.0
            t_crit95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
            ci95_low = mean_diff - t_crit95 * se
            ci95_high = mean_diff + t_crit95 * se

            if np.allclose(diff, 0.0):
                t_stat, t_p = 0.0, 1.0
                w_stat, w_p = 0.0, 1.0
                cohens_dz = 0.0
            else:
                if std_diff == 0.0:
                    t_stat, t_p = float(np.sign(mean_diff) * np.inf), 0.0
                    cohens_dz = float(np.sign(mean_diff) * np.inf)
                else:
                    t_res = stats.ttest_rel(a, b)
                    t_stat = float(t_res.statistic)
                    t_p = float(t_res.pvalue)
                    cohens_dz = float(mean_diff / std_diff)
                try:
                    w_res = stats.wilcoxon(a, b, zero_method="wilcox")
                    w_stat = float(w_res.statistic)
                    w_p = float(w_res.pvalue)
                except ValueError:
                    w_stat, w_p = np.nan, np.nan

            if metric == "ece":
                tost_margin: float = float(ece_tost_margin)
                tost_p, ci90_low, ci90_high = tost_equivalence_paired(diff, margin=tost_margin)
            else:
                tost_margin, tost_p, ci90_low, ci90_high = np.nan, np.nan, np.nan, np.nan

            is_primary = (model_a, model_b, metric) in PRIMARY_TABLE3_HYPOTHESES

            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "threshold_mode": mode,
                    "n_seeds": int(n),
                    "mean_a": float(a.mean()),
                    "mean_b": float(b.mean()),
                    "delta_a_minus_b": mean_diff,
                    "std_diff": std_diff,
                    "ci95_low": float(ci95_low),
                    "ci95_high": float(ci95_high),
                    "cohens_dz": cohens_dz,
                    "t_stat": t_stat,
                    "t_pvalue": t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_pvalue": w_p,
                    "sig_p05": bool(t_p < 0.05),
                    "is_primary_table3": bool(is_primary),
                    "p_holm_14": np.nan,
                    "sig_holm_14": False,
                    "p_holm_36": np.nan,
                    "sig_holm_36": False,
                    "tost_margin": tost_margin,
                    "tost_pvalue": tost_p,
                    "ci90_low": ci90_low,
                    "ci90_high": ci90_high,
                }
            )

    out = pd.DataFrame(rows)
    if len(out) > 0:
        p36 = holm_bonferroni(out["t_pvalue"].to_numpy(dtype=np.float64))
        out["p_holm_36"] = p36
        out["sig_holm_36"] = p36 < 0.05

        mask14 = out["is_primary_table3"].to_numpy(dtype=bool)
        if mask14.any():
            p14 = holm_bonferroni(out.loc[mask14, "t_pvalue"].to_numpy(dtype=np.float64))
            out.loc[mask14, "p_holm_14"] = p14
            out.loc[mask14, "sig_holm_14"] = p14 < 0.05

    return out


def _fast_ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_N_BINS) -> float:
    bin_ids = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(bin_ids, minlength=n_bins).astype(np.float64)
    sum_y = np.bincount(bin_ids, weights=y, minlength=n_bins)
    sum_p = np.bincount(bin_ids, weights=p, minlength=n_bins)
    return float(np.sum(np.abs(sum_y - sum_p)) / len(y))


def _fast_ap_roc_brier_ece(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (AP, ROC-AUC, Brier, ECE) quickly for paired bootstrap replicates."""
    y_f = y.astype(np.float64, copy=False)
    n = float(len(y))
    n_pos = float(y_f.sum())
    n_neg = n - n_pos

    order = np.argsort(-p, kind="mergesort")
    y_sorted = y_f[order]
    p_sorted = p[order]
    tp = np.cumsum(y_sorted)

    # Identify end of each distinct score group to handle ties identically to sklearn.
    distinct = np.r_[np.where(p_sorted[1:] != p_sorted[:-1])[0], len(p_sorted) - 1]
    tp_d = tp[distinct]
    ranks_d = (distinct + 1).astype(np.float64)
    fp_d = ranks_d - tp_d

    # Average Precision (stepwise sum of delta_recall * precision)
    tp_prev = np.r_[0.0, tp_d[:-1]]
    ap = float(np.sum((tp_d - tp_prev) / n_pos * (tp_d / ranks_d))) if n_pos > 0 else 0.0

    # ROC-AUC via trapezoidal rule over distinct thresholds
    tpr = np.r_[0.0, tp_d / n_pos] if n_pos > 0 else np.zeros(len(tp_d) + 1)
    fpr = np.r_[0.0, fp_d / n_neg] if n_neg > 0 else np.zeros(len(fp_d) + 1)
    roc = float(np.trapezoid(tpr, fpr))

    brier = float(np.mean((p - y_f) ** 2))
    ece = _fast_ece(y_f, p, n_bins=ECE_N_BINS)
    return ap, roc, brier, ece


def paired_bootstrap_seed42(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired nonparametric bootstrap on the independent seed-42 test set (38,052 rows)."""
    pairs = (
        ("BayesianNetwork", "CategoricalNB"),
        ("MLP + Temp. Scaling", "LogisticRegression"),
        ("MLP + Temp. Scaling", "BayesianNetwork"),
        ("MLP (pos_weight) + Temp. Scaling", "MLP (pos_weight)"),
    )
    metric_names = ("pr_auc", "roc_auc", "brier_score", "ece")
    needed_models = sorted({m for pair in pairs for m in pair})

    y = np.asarray(y_test, dtype=np.int64)
    p_clipped = {m: np.clip(np.asarray(probs_map[m], dtype=np.float64), 0.0, 1.0) for m in needed_models}

    # Verify fast implementation matches sklearn / reference on full seed-42 test set
    obs: dict[str, dict[str, float]] = {}
    for m in needed_models:
        ap_f, roc_f, brier_f, ece_f = _fast_ap_roc_brier_ece(y, p_clipped[m])
        assert np.isclose(ap_f, average_precision_score(y, p_clipped[m]), atol=1e-10)
        assert np.isclose(roc_f, roc_auc_score(y, p_clipped[m]), atol=1e-10)
        ece_ref, _ = expected_calibration_error(y, p_clipped[m], n_bins=ECE_N_BINS)
        assert np.isclose(ece_f, ece_ref, atol=1e-10)
        obs[m] = {"pr_auc": ap_f, "roc_auc": roc_f, "brier_score": brier_f, "ece": ece_f}

    rng = np.random.default_rng(seed)
    n = len(y)
    boot_vals: dict[str, dict[str, np.ndarray]] = {
        m: {k: np.empty(n_resamples, dtype=np.float64) for k in metric_names}
        for m in needed_models
    }

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        for m in needed_models:
            ap_b, roc_b, brier_b, ece_b = _fast_ap_roc_brier_ece(yb, p_clipped[m][idx])
            boot_vals[m]["pr_auc"][b] = ap_b
            boot_vals[m]["roc_auc"][b] = roc_b
            boot_vals[m]["brier_score"][b] = brier_b
            boot_vals[m]["ece"][b] = ece_b

    rows: list[dict[str, object]] = []
    for model_a, model_b in pairs:
        for metric in metric_names:
            obs_d = obs[model_a][metric] - obs[model_b][metric]
            boot_d = boot_vals[model_a][metric] - boot_vals[model_b][metric]
            lo, hi = np.quantile(boot_d, [0.025, 0.975])
            # Two-sided centered bootstrap p-value with +1 Monte Carlo correction.
            p_boot = float((1.0 + np.sum(np.abs(boot_d - obs_d) >= abs(obs_d))) / (n_resamples + 1.0))
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "n_test": int(n),
                    "n_resamples": int(n_resamples),
                    "obs_a": float(obs[model_a][metric]),
                    "obs_b": float(obs[model_b][metric]),
                    "delta_a_minus_b": float(obs_d),
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "p_boot": p_boot,
                    "p_boot_holm": np.nan,
                    "sig_boot_holm": False,
                }
            )

    df_boot = pd.DataFrame(rows)
    p_adj = holm_bonferroni(df_boot["p_boot"].to_numpy(dtype=np.float64))
    df_boot["p_boot_holm"] = p_adj
    df_boot["sig_boot_holm"] = p_adj < 0.05
    return df_boot


def evaluate_screening_thresholds(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    tuned_thresholds: dict[str, float],
    fixed_thresholds: tuple[float, ...] = (0.10, 0.15, 0.20, 0.50),
) -> pd.DataFrame:
    """Evaluate sensitivity, specificity, PPV, NPV, FN, and Macro-F1 across thresholds."""
    y = np.asarray(y_test, dtype=np.int64)
    models = ("CategoricalNB", "LogisticRegression", "BayesianNetwork", "MLP + Temp. Scaling")
    rows: list[dict[str, object]] = []

    for model in models:
        p = np.clip(np.asarray(probs_map[model], dtype=np.float64), 0.0, 1.0)
        specs: list[tuple[str, float]] = [(f"{t:.2f}", float(t)) for t in fixed_thresholds]
        if model in tuned_thresholds:
            specs.insert(3, ("tau_val_tuned", float(tuned_thresholds[model])))
        for label, thr in specs:
            pred = (p >= thr).astype(np.int64)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
            fn_rate = float(fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
            macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
            rows.append(
                {
                    "model": model,
                    "threshold_label": label,
                    "threshold": float(thr),
                    "sensitivity": sens,
                    "specificity": spec,
                    "ppv": ppv,
                    "npv": npv,
                    "fn_count": int(fn),
                    "fn_rate_pct": fn_rate,
                    "fp_count": int(fp),
                    "tp_count": int(tp),
                    "tn_count": int(tn),
                    "macro_f1": macro_f1,
                }
            )

    return pd.DataFrame(rows)


def benchmark_preprocessing_and_inference(
    csv_path: Path,
    summary_df: pd.DataFrame,
    baseline_dir: Path = BASELINE_OUTPUT_DIR,
    bn_dir: Path = BN_OUTPUT_DIR,
    mlp_dir: Path = MLP_OUTPUT_DIR,
    seed: int = SEEDS[0],
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Measure CPU preprocessing transform cost and tag inference device per model."""
    import time

    X, y_binary, _ = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)
    tr_idx, _, te_idx = make_stratified_splits(
        X, y_all, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
    )
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    X_tr_np = X_tr.to_numpy(dtype=float)
    X_te_np = X_te.to_numpy(dtype=float)

    disc = ClinicalDiscretizer().fit(X_tr)
    scaler = build_continuous_scaler().fit(X_tr_np)

    disc_times = []
    scale_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = disc.transform(X_te)
        disc_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        _ = scaler.transform(X_te_np)
        scale_times.append(time.perf_counter() - t1)

    disc_med = float(np.median(disc_times))
    scale_med = float(np.median(scale_times))

    mlp_device = "cuda"
    mlp_meta = mlp_dir / "experiment_metadata.json"
    if mlp_meta.exists():
        meta = json.loads(mlp_meta.read_text(encoding="utf-8"))
        mlp_device = str(meta.get("device", "cuda"))

    def_sum = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")
    rows: list[dict[str, object]] = []
    for model in CANONICAL_MODEL_ORDER:
        if model not in def_sum.index:
            continue
        is_disc = model in ("CategoricalNB", "BayesianNetwork")
        is_mlp = model.startswith("MLP")
        preproc_name = "ClinicalDiscretizer" if is_disc else "StandardScaler"
        preproc_sec = disc_med if is_disc else scale_med
        infer_sec = float(def_sum.loc[model, "infer_time_sec_mean"])
        rows.append(
            {
                "model": model,
                "inference_device": f"GPU ({mlp_device})" if is_mlp else "CPU",
                "preprocessor": preproc_name,
                "preproc_test_median_sec": preproc_sec,
                "infer_test_mean_sec": infer_sec,
                "total_e2e_test_sec": preproc_sec + infer_sec,
                "n_test_rows": int(len(X_te)),
            }
        )
    return pd.DataFrame(rows)


def _load_or_compute_baseline_seed42(
    baseline_dir: Path,
    csv_path: Path,
    seed: int = SEEDS[0],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    npz_path = baseline_dir / "seed42_test_probs.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        return d["y_test"], {
            "CategoricalNB": d["categorical_nb"],
            "LogisticRegression": d["logistic_regression"],
        }

    X, y_binary, _ = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)
    tr_idx, _, te_idx = make_stratified_splits(
        X, y_all, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
    )
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    disc = ClinicalDiscretizer().fit(X_tr)
    nb = CategoricalNB(alpha=1.0, min_categories=disc.min_categories_)
    nb.fit(disc.transform(X_tr), y_tr)
    p_nb = nb.predict_proba(disc.transform(X_te))[:, 1]

    scaler = build_continuous_scaler().fit(X_tr.to_numpy(dtype=float))
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight=None, random_state=seed)
    lr.fit(scaler.transform(X_tr.to_numpy(dtype=float)), y_tr)
    p_lr = lr.predict_proba(scaler.transform(X_te.to_numpy(dtype=float)))[:, 1]

    return y_te, {"CategoricalNB": p_nb, "LogisticRegression": p_lr}


def plot_main_pr_roc_curves(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    models = [
        "CategoricalNB",
        "LogisticRegression",
        "BayesianNetwork",
        "MLP + Temp. Scaling",
        "MLP (pos_weight) + Temp. Scaling",
    ]
    styles = ["-", "--", "-", "-", ":"]
    default_sum = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=300)
    prior = float(y_test.mean())

    for m, ls in zip(models, styles):
        p = probs_map[m]
        c = PALETTE[m]
        prec, rec, _ = precision_recall_curve(y_test, p)
        axes[0].plot(
            rec, prec, color=c, linestyle=ls, linewidth=1.8,
            label=f"{m} ({default_sum.loc[m, 'pr_auc_fmt']})",
        )
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[1].plot(
            fpr, tpr, color=c, linestyle=ls, linewidth=1.8,
            label=f"{m} ({default_sum.loc[m, 'roc_auc_fmt']})",
        )

    axes[0].axhline(prior, color="#555555", linestyle="-.", linewidth=0.9, label=f"Prior ({prior:.3f})")
    axes[0].set_title("A. Kurva Precision–Recall (PR-AUC 5 seed)", fontweight="bold", pad=8)
    axes[0].set_xlabel("Recall (Kelas Berisiko)")
    axes[0].set_ylabel("Precision (Kelas Berisiko)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].legend(loc="upper right", fontsize=7.6, frameon=True)

    axes[1].plot([0, 1], [0, 1], color="#555555", linestyle="-.", linewidth=0.9, label="Acak (0.5000)")
    axes[1].set_title("B. Kurva ROC (ROC-AUC 5 seed)", fontweight="bold", pad=8)
    axes[1].set_xlabel("False Positive Rate (1 − Spesifisitas)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(loc="lower right", fontsize=7.6, frameon=True)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Perbandingan Kurva Diskriminasi: Baseline vs Bayesian Network vs PyTorch MLP (Plot: Seed 42)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_main_reliability_calibration(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    models = [
        "CategoricalNB",
        "BayesianNetwork",
        "LogisticRegression",
        "MLP (PyTorch)",
        "MLP + Temp. Scaling",
        "MLP (pos_weight) + Temp. Scaling",
    ]
    default_sum = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), dpi=300)

    for ax, name in zip(axes.ravel(), models):
        probs = probs_map[name]
        color = PALETTE[name]
        ece_ref, bin_df = expected_calibration_error(y_test, probs, n_bins=ECE_N_BINS)
        valid = bin_df.dropna(subset=["mean_prob", "pos_rate"])

        hist_edges = np.linspace(0.0, 1.0, ECE_N_BINS + 1)
        hist_counts, _ = np.histogram(probs, bins=hist_edges)
        ax_hist = ax.twinx()
        ax_hist.hist(
            probs, bins=hist_edges, color=color, alpha=0.16, edgecolor=color, linewidth=0.5,
        )
        ax_hist.set_ylabel("Sampel Uji", fontsize=7.8, color="#555555")
        ax_hist.tick_params(axis="y", labelsize=7.2, colors="#555555")
        ax_hist.set_ylim(0, max(int(hist_counts.max()), 1) * 1.18)
        ax_hist.grid(False)

        ax.plot([0, 1], [0, 1], linestyle="--", color="#333333", linewidth=1.0, label="Sempurna")
        ax.plot(
            valid["mean_prob"], valid["pos_rate"],
            marker="o", markersize=4.8, linewidth=1.9, color=color, label="Reliabilitas",
        )
        ax.set_zorder(ax_hist.get_zorder() + 1)
        ax.patch.set_visible(False)

        ece_5 = default_sum.loc[name, "ece_fmt"]
        brier_5 = default_sum.loc[name, "brier_score_fmt"]
        ax.set_title(name, fontweight="bold", fontsize=10, pad=6)
        ax.set_xlabel("Rata-rata Probabilitas Prediksi", fontsize=8.5)
        ax.set_ylabel("Fraksi Positif Aktual", fontsize=8.5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.text(
            0.03, 0.95,
            f"ECE (5 seed): {ece_5}\nBrier (5 seed): {brier_5}\nECE (seed 42): {ece_ref:.4f}",
            transform=ax.transAxes,
            va="top", ha="left", fontsize=7.4,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        ax.legend(loc="lower right", fontsize=7.4, frameon=True)

    fig.suptitle(
        "Reliability Diagram Lintas Paradigma (15 Bin Seragam; Histogram Sampel Tanpa Kliping)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_main_metrics_tradeoff(summary_df: pd.DataFrame, out_path: Path) -> None:
    models = [
        "CategoricalNB",
        "BayesianNetwork",
        "LogisticRegression",
        "LogisticRegression (balanced)",
        "MLP (PyTorch)",
        "MLP + Temp. Scaling",
        "MLP (pos_weight)",
        "MLP (pos_weight) + Temp. Scaling",
    ]
    short_labels = [
        "CatNB",
        "BayesNet\n(HC+BIC)",
        "LogReg",
        "LogReg\n(bal.)",
        "MLP\n(raw)",
        "MLP\n(+TS)",
        "MLP\n(pw)",
        "MLP\n(pw+TS)",
    ]
    tuned = summary_df[summary_df["threshold_mode"] == "val_tuned_f1"].set_index("model")
    default = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    x = np.arange(len(models))
    w = 0.26

    disc_specs = [
        ("Macro-F1 (τ* Val)", tuned, "macro_f1", "#0072B2"),
        ("PR-AUC", default, "pr_auc", "#009E73"),
        ("ROC-AUC", default, "roc_auc", "#E69F00"),
    ]
    for idx, (label, tbl, col, color) in enumerate(disc_specs):
        means = [float(tbl.loc[m, f"{col}_mean"]) for m in models]
        stds = [float(tbl.loc[m, f"{col}_std"]) for m in models]
        bars = axes[0].bar(
            x + (idx - 1) * w, means, width=w, yerr=stds, capsize=2.5,
            color=color, edgecolor="#222222", linewidth=0.45, label=label,
        )
        for bar, val, sd in zip(bars, means, stds):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, val + sd + 0.012,
                f"{val:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=90,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8)
    axes[0].set_ylim(0.0, 1.07)
    axes[0].set_ylabel("Skor (Lebih Tinggi Lebih Baik)")
    axes[0].set_title("A. Diskriminasi (5 Seed, Mean ± SD)", fontweight="bold", pad=8)
    axes[0].legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True)

    w2 = 0.36
    cal_specs = [
        ("Brier Score", default, "brier_score", "#4C72B0"),
        ("ECE (15 bin)", default, "ece", "#C44E52"),
    ]
    max_cal = 0.0
    for idx, (label, tbl, col, color) in enumerate(cal_specs):
        means = [float(tbl.loc[m, f"{col}_mean"]) for m in models]
        stds = [float(tbl.loc[m, f"{col}_std"]) for m in models]
        max_cal = max(max_cal, max(means))
        bars = axes[1].bar(
            x + (idx - 0.5) * w2, means, width=w2, yerr=stds, capsize=2.5,
            color=color, edgecolor="#222222", linewidth=0.45, label=label,
        )
        for bar, val, sd in zip(bars, means, stds):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, val + sd + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90,
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8)
    axes[1].set_ylim(0.0, max_cal * 1.28)
    axes[1].set_ylabel("Kesalahan Kalibrasi (Lebih Rendah Lebih Baik)")
    axes[1].set_title("B. Kalibrasi Probabilitas (5 Seed, Mean ± SD)", fontweight="bold", pad=8)
    axes[1].legend(loc="upper left", fontsize=8, frameon=True)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Perbandingan Terpadu Diskriminasi dan Kalibrasi Seluruh Model Utama & Pembanding",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_main_fn_error_profiles(fn_df: pd.DataFrame, out_path: Path) -> None:
    models = ["CategoricalNB", "BayesianNetwork", "LogisticRegression", "MLP + Temp. Scaling"]
    sub = fn_df[(fn_df["threshold_mode"] == "val_tuned_f1") & (fn_df["model"].isin(models))].set_index("model")

    panels = [
        ("BMI", "Rata-rata BMI (kg/m²)", 1.0),
        ("HighBP", "Proporsi HighBP = 1 (%)", 100.0),
        ("GenHlth", "Rata-rata GenHlth (1–5)", 1.0),
        ("PhysHlth", "Rata-rata PhysHlth (hari)", 1.0),
    ]
    short_labels = ["CatNB", "BayesNet", "LogReg", "MLP+TS"]
    x = np.arange(len(models))
    w = 0.35

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.4), dpi=300)
    for ax, (feat, ylabel, scale) in zip(axes, panels):
        fn_vals = [float(sub.loc[m, f"fn_{feat}_mean_mean"]) * scale for m in models]
        tp_vals = [float(sub.loc[m, f"tp_{feat}_mean_mean"]) * scale for m in models]
        b_fn = ax.bar(x - w / 2, fn_vals, width=w, color="#C44E52", edgecolor="#222222", linewidth=0.5, label="False Negative (FN)")
        b_tp = ax.bar(x + w / 2, tp_vals, width=w, color="#009E73", edgecolor="#222222", linewidth=0.5, label="True Positive (TP)")
        ymax = max(max(fn_vals), max(tp_vals))
        ax.set_ylim(0, ymax * 1.24)
        for bar, val in zip(b_fn, fn_vals):
            fmt = f"{val:.1f}%" if scale == 100.0 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.025, fmt, ha="center", va="bottom", fontsize=7.0)
        for bar, val in zip(b_tp, tp_vals):
            fmt = f"{val:.1f}%" if scale == 100.0 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.025, fmt, ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.2, rotation=15)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(feat, fontweight="bold", fontsize=10, pad=6)
        sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, fontsize=9)
    fig.suptitle(
        "Perbandingan Profil Pasien False Negative vs True Positive (Test Set, Mean 5 Seed, τ* Val)",
        fontsize=11.8,
        fontweight="bold",
        y=1.07,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_comparison(
    baseline_dir: Path = BASELINE_OUTPUT_DIR,
    bn_dir: Path = BN_OUTPUT_DIR,
    mlp_dir: Path = MLP_OUTPUT_DIR,
    out_dir: Path = COMPARISON_OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    csv_path: Path = DATASET_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combine all 9 model entries, run paired stats, and generate comparison plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_csv(baseline_dir / "per_seed_results.csv")
    df_bn = pd.read_csv(bn_dir / "per_seed_results.csv")
    df_mlp = pd.read_csv(mlp_dir / "per_seed_results.csv")

    df_all = pd.concat([df_base, df_bn, df_mlp], ignore_index=True)
    order_map = {m: i for i, m in enumerate(CANONICAL_MODEL_ORDER)}
    df_all["_order"] = df_all["model"].map(order_map)
    df_all = df_all.sort_values(["_order", "threshold_mode", "seed"]).drop(columns=["_order"]).reset_index(drop=True)
    df_all.to_csv(out_dir / "all_models_per_seed.csv", index=False)

    summary_df = summarize_results(df_all, group_cols=("model", "threshold_mode"))
    summary_df["_order"] = summary_df["model"].map(order_map)
    summary_df = summary_df.sort_values(["_order", "threshold_mode"]).drop(columns=["_order"]).reset_index(drop=True)
    summary_df.to_csv(out_dir / "all_models_summary.csv", index=False)

    stats_df = paired_statistical_comparison(df_all)
    stats_df.to_csv(out_dir / "statistical_tests.csv", index=False)

    fn_base = pd.read_csv(baseline_dir / "fn_error_analysis.csv")
    fn_bn = pd.read_csv(bn_dir / "fn_error_analysis.csv")
    fn_mlp = pd.read_csv(mlp_dir / "fn_error_analysis.csv")
    fn_all = pd.concat([fn_base, fn_bn, fn_mlp], ignore_index=True)
    fn_all.to_csv(out_dir / "fn_comparison_summary.csv", index=False)

    # Gather seed 42 test probabilities across models for curves & reliability diagrams
    y_base, base_probs = _load_or_compute_baseline_seed42(baseline_dir, csv_path)
    bn_npz = np.load(bn_dir / "seed42_test_probs.npz")
    mlp_npz = np.load(mlp_dir / "seed42_test_probs.npz")
    assert np.array_equal(y_base, bn_npz["y_test"]) and np.array_equal(y_base, mlp_npz["y_test"]), (
        "Seed 42 test labels mismatch across model pipelines!"
    )

    probs_map = {
        "CategoricalNB": base_probs["CategoricalNB"],
        "LogisticRegression": base_probs["LogisticRegression"],
        "BayesianNetwork": bn_npz["bayesian_network"],
        "MLP (PyTorch)": mlp_npz["mlp_raw"],
        "MLP + Temp. Scaling": mlp_npz["mlp_ts"],
        "MLP (pos_weight)": mlp_npz["mlp_pw_raw"],
        "MLP (pos_weight) + Temp. Scaling": mlp_npz["mlp_pw_ts"],
    }

    plot_main_pr_roc_curves(y_base, probs_map, summary_df, figures_dir / "main_pr_roc_curves.png")
    plot_main_reliability_calibration(y_base, probs_map, summary_df, figures_dir / "main_reliability_calibration.png")
    plot_main_metrics_tradeoff(summary_df, figures_dir / "main_metrics_tradeoff.png")
    plot_main_fn_error_profiles(fn_all, figures_dir / "main_fn_error_profiles.png")

    # Peer-review revisions: paired bootstrap on independent seed-42 test set,
    # alternative screening thresholds, and CPU/GPU preprocessing timing audit.
    boot_df = paired_bootstrap_seed42(y_base, probs_map, n_resamples=2000, seed=SEEDS[0])
    boot_df.to_csv(out_dir / "bootstrap_seed42.csv", index=False)

    tuned_seed42 = (
        df_all[(df_all["seed"] == SEEDS[0]) & (df_all["threshold_mode"] == "val_tuned_f1")]
        .set_index("model")["threshold"]
        .to_dict()
    )
    thr_df = evaluate_screening_thresholds(y_base, probs_map, tuned_thresholds=tuned_seed42)
    thr_df.to_csv(out_dir / "screening_thresholds_seed42.csv", index=False)

    timing_df = benchmark_preprocessing_and_inference(
        csv_path=csv_path,
        summary_df=summary_df,
        baseline_dir=baseline_dir,
        bn_dir=bn_dir,
        mlp_dir=mlp_dir,
        seed=SEEDS[0],
    )
    timing_df.to_csv(out_dir / "preprocessing_timing_seed42.csv", index=False)

    return summary_df, stats_df, fn_all
