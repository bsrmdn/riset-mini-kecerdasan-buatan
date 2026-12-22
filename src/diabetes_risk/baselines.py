"""5-seed anti-leakage baseline experiment suite (Naive Bayes & Logistic Regression)."""

import json
import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.naive_bayes import CategoricalNB, GaussianNB

from .config import (
    BASELINE_OUTPUT_DIR,
    DATASET_PATH,
    ECE_N_BINS,
    FIGURES_DIR,
    SEEDS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .data import load_dataset, make_stratified_splits
from .metrics import (
    evaluate_predictions,
    expected_calibration_error,
    summarize_results,
    tune_threshold_macro_f1,
)
from .preprocessing import ClinicalDiscretizer, build_continuous_scaler

sns.set_theme(style="whitegrid", context="paper", font_scale=1.02)

MODEL_ORDER: tuple[str, ...] = (
    "CategoricalNB",
    "GaussianNB",
    "LogisticRegression",
    "LogisticRegression (balanced)",
)

MODEL_COLORS: dict[str, str] = {
    "CategoricalNB": "#0072B2",
    "GaussianNB": "#009E73",
    "LogisticRegression": "#D55E00",
    "LogisticRegression (balanced)": "#CC79A7",
}

MODEL_STYLES: dict[str, str] = {
    "CategoricalNB": "-",
    "GaussianNB": "--",
    "LogisticRegression": "-",
    "LogisticRegression (balanced)": ":",
}

ERROR_PROFILE_FEATURES: tuple[str, ...] = (
    "BMI",
    "HighBP",
    "HighChol",
    "GenHlth",
    "Age",
    "DiffWalk",
    "PhysHlth",
    "HeartDiseaseorAttack",
)


def _fit_and_predict_model(
    model_name: str,
    X_train_disc: np.ndarray,
    X_val_disc: np.ndarray,
    X_test_disc: np.ndarray,
    min_categories: np.ndarray,
    X_train_std: np.ndarray,
    X_val_std: np.ndarray,
    X_test_std: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit one baseline strictly on train, return val/test probabilities and timings."""
    if model_name == "CategoricalNB":
        model = CategoricalNB(alpha=1.0, min_categories=min_categories)
        X_tr, X_va, X_te = X_train_disc, X_val_disc, X_test_disc
    elif model_name == "GaussianNB":
        model = GaussianNB()
        X_tr, X_va, X_te = X_train_std, X_val_std, X_test_std
    elif model_name == "LogisticRegression":
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight=None,
            random_state=seed,
        )
        X_tr, X_va, X_te = X_train_std, X_val_std, X_test_std
    elif model_name == "LogisticRegression (balanced)":
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        )
        X_tr, X_va, X_te = X_train_std, X_val_std, X_test_std
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    t0 = time.perf_counter()
    model.fit(X_tr, y_train)
    train_time = time.perf_counter() - t0

    val_prob = model.predict_proba(X_va)[:, 1]

    t1 = time.perf_counter()
    test_prob = model.predict_proba(X_te)[:, 1]
    infer_time = time.perf_counter() - t1

    if not (np.all(np.isfinite(val_prob)) and np.all(np.isfinite(test_prob))):
        raise RuntimeError(f"Non-finite predicted probabilities encountered in {model_name} (seed={seed}).")

    return val_prob, test_prob, float(train_time), float(infer_time)


def plot_pr_roc_curves(
    y_test_ref: np.ndarray,
    probs_ref: dict[str, np.ndarray],
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot PR and ROC curves (seed 42) with 5-seed mean ± std AUC in the legend."""
    default_sum = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)

    baseline_prev = float(y_test_ref.mean())

    for name in MODEL_ORDER:
        probs = probs_ref[name]
        color = MODEL_COLORS[name]
        ls = MODEL_STYLES[name]

        prec, rec, _ = precision_recall_curve(y_test_ref, probs)
        pr_fmt = default_sum.loc[name, "pr_auc_fmt"]
        axes[0].plot(rec, prec, color=color, linestyle=ls, linewidth=1.9, label=f"{name} ({pr_fmt})")

        fpr, tpr, _ = roc_curve(y_test_ref, probs)
        roc_fmt = default_sum.loc[name, "roc_auc_fmt"]
        axes[1].plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.9, label=f"{name} ({roc_fmt})")

    axes[0].axhline(baseline_prev, color="#555555", linestyle="-.", linewidth=1.0, label=f"No-skill prior ({baseline_prev:.3f})")
    axes[0].set_title("A. Kurva Precision–Recall (PR-AUC 5 seed)", fontweight="bold", pad=8)
    axes[0].set_xlabel("Recall (Kelas Berisiko)")
    axes[0].set_ylabel("Precision (Kelas Berisiko)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)

    axes[1].plot([0, 1], [0, 1], color="#555555", linestyle="-.", linewidth=1.0, label="Acak (0.5000)")
    axes[1].set_title("B. Kurva ROC (ROC-AUC 5 seed)", fontweight="bold", pad=8)
    axes[1].set_xlabel("False Positive Rate (1 − Spesifisitas)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(loc="lower right", fontsize=8, frameon=True)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Perbandingan Kurva Diskriminasi Baseline (Plot: Seed 42; Angka Legenda: Mean ± SD 5 Seed)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    y_test_ref: np.ndarray,
    probs_ref: dict[str, np.ndarray],
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 2x2 reliability diagrams + confidence histograms across the 4 baselines."""
    default_sum = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), dpi=300)

    for ax, name in zip(axes.ravel(), MODEL_ORDER):
        probs = probs_ref[name]
        color = MODEL_COLORS[name]
        ece_ref, bin_df = expected_calibration_error(y_test_ref, probs, n_bins=ECE_N_BINS)
        valid = bin_df.dropna(subset=["mean_prob", "pos_rate"])

        # Probability density histogram on secondary axis (unclipped per subplot)
        hist_edges = np.linspace(0.0, 1.0, ECE_N_BINS + 1)
        hist_counts, _ = np.histogram(probs, bins=hist_edges)
        ax_hist = ax.twinx()
        ax_hist.hist(
            probs,
            bins=hist_edges,
            color=color,
            alpha=0.16,
            edgecolor=color,
            linewidth=0.5,
        )
        ax_hist.set_ylabel("Jumlah Sampel Uji", fontsize=8, color="#555555")
        ax_hist.tick_params(axis="y", labelsize=7.5, colors="#555555")
        ax_hist.set_ylim(0, max(int(hist_counts.max()), 1) * 1.18)
        ax_hist.grid(False)

        ax.plot([0, 1], [0, 1], linestyle="--", color="#333333", linewidth=1.1, label="Kalibrasi sempurna")
        ax.plot(
            valid["mean_prob"],
            valid["pos_rate"],
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            color=color,
            label="Kurva reliabilitas",
        )
        ax.set_zorder(ax_hist.get_zorder() + 1)
        ax.patch.set_visible(False)

        ece_5 = default_sum.loc[name, "ece_fmt"]
        brier_5 = default_sum.loc[name, "brier_score_fmt"]
        ax.set_title(name, fontweight="bold", fontsize=10.5, pad=6)
        ax.set_xlabel("Rata-rata Probabilitas Prediksi")
        ax.set_ylabel("Fraksi Positif Aktual")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.text(
            0.03,
            0.95,
            f"ECE (5 seed): {ece_5}\nBrier (5 seed): {brier_5}\nECE (seed 42): {ece_ref:.4f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle(
        "Reliability Diagram & Distribusi Probabilitas Prediksi Baseline (15 Bin Seragam)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot grouped bar chart with ± std error bars for key metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    short_names = ["CatNB", "GaussNB", "LogReg", "LogReg\n(bal.)"]
    x = np.arange(len(MODEL_ORDER))
    w = 0.25

    # Panel A: Threshold-tuned Macro-F1, Recall, PR-AUC
    tuned = summary_df[summary_df["threshold_mode"] == "val_tuned_f1"].set_index("model")
    default = summary_df[summary_df["threshold_mode"] == "default_0.50"].set_index("model")

    metrics_a = [
        ("Macro-F1 (τ* Val)", tuned, "macro_f1", "#0072B2"),
        ("Recall+ (τ* Val)", tuned, "recall_pos", "#D55E00"),
        ("PR-AUC", default, "pr_auc", "#009E73"),
    ]
    for idx, (label, tbl, col, color) in enumerate(metrics_a):
        means = [float(tbl.loc[m, f"{col}_mean"]) for m in MODEL_ORDER]
        stds = [float(tbl.loc[m, f"{col}_std"]) for m in MODEL_ORDER]
        bars = axes[0].bar(
            x + (idx - 1) * w,
            means,
            width=w,
            yerr=stds,
            capsize=3,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=label,
        )
        for bar, val, sd in zip(bars, means, stds):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + sd + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=0,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=9)
    axes[0].set_ylim(0, 0.90)
    axes[0].set_ylabel("Skor (Lebih Tinggi Lebih Baik)")
    axes[0].set_title("A. Metrik Diskriminasi (5 Seed, Mean ± SD)", fontweight="bold", pad=8)
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)

    # Panel B: Calibration errors (lower is better)
    w2 = 0.34
    metrics_b = [
        ("Brier Score", default, "brier_score", "#4C72B0"),
        ("ECE (15 bin)", default, "ece", "#C44E52"),
    ]
    for idx, (label, tbl, col, color) in enumerate(metrics_b):
        means = [float(tbl.loc[m, f"{col}_mean"]) for m in MODEL_ORDER]
        stds = [float(tbl.loc[m, f"{col}_std"]) for m in MODEL_ORDER]
        bars = axes[1].bar(
            x + (idx - 0.5) * w2,
            means,
            width=w2,
            yerr=stds,
            capsize=3,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=label,
        )
        for bar, val, sd in zip(bars, means, stds):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + sd + 0.006,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=9)
    max_cal = max(
        float(default[f"{c}_mean"].max()) for c in ("brier_score", "ece")
    )
    axes[1].set_ylim(0, max_cal * 1.24)
    axes[1].set_ylabel("Kesalahan Kalibrasi (Lebih Rendah Lebih Baik)")
    axes[1].set_title("B. Metrik Kalibrasi Probabilitas (5 Seed)", fontweight="bold", pad=8)
    axes[1].legend(loc="upper left", fontsize=8, frameon=True)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Ringkasan Performa Diskriminasi vs Kalibrasi pada Empat Varian Baseline",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_baselines(
    csv_path: Path = DATASET_PATH,
    out_dir: Path = BASELINE_OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 4 baseline variants across 5 seeds with strict anti-leakage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X, y_binary, _ = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)

    per_seed_rows: list[dict[str, object]] = []
    fn_rows: list[dict[str, object]] = []
    y_test_ref: np.ndarray | None = None
    probs_ref: dict[str, np.ndarray] = {}
    split_sizes: dict[str, int] = {}

    for seed in seeds:
        train_idx, val_idx, test_idx = make_stratified_splits(
            X, y_all, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
        )
        if not split_sizes:
            split_sizes = {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            }

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]
        X_test = X.iloc[test_idx]
        y_train = y_all[train_idx]
        y_val = y_all[val_idx]
        y_test = y_all[test_idx]

        # Fit ALL preprocessing strictly on Train
        discretizer = ClinicalDiscretizer().fit(X_train)
        X_train_disc = discretizer.transform(X_train)
        X_val_disc = discretizer.transform(X_val)
        X_test_disc = discretizer.transform(X_test)

        scaler = build_continuous_scaler().fit(X_train.to_numpy(dtype=float))
        X_train_std = scaler.transform(X_train.to_numpy(dtype=float))
        X_val_std = scaler.transform(X_val.to_numpy(dtype=float))
        X_test_std = scaler.transform(X_test.to_numpy(dtype=float))

        if seed == seeds[0]:
            y_test_ref = y_test.copy()

        for model_name in MODEL_ORDER:
            val_prob, test_prob, train_time, infer_time = _fit_and_predict_model(
                model_name=model_name,
                X_train_disc=X_train_disc,
                X_val_disc=X_val_disc,
                X_test_disc=X_test_disc,
                min_categories=discretizer.min_categories_,
                X_train_std=X_train_std,
                X_val_std=X_val_std,
                X_test_std=X_test_std,
                y_train=y_train,
                seed=seed,
            )

            if seed == seeds[0]:
                probs_ref[model_name] = test_prob.copy()

            tau_star, val_best_f1 = tune_threshold_macro_f1(y_val, val_prob)

            for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_star)):
                metrics = evaluate_predictions(y_test, test_prob, threshold=thr, n_bins=ECE_N_BINS)
                row: dict[str, object] = {
                    "seed": int(seed),
                    "model": model_name,
                    "threshold_mode": mode,
                    "val_macro_f1_at_tau": float(val_best_f1) if mode == "val_tuned_f1" else np.nan,
                    **metrics,
                    "train_time_sec": train_time,
                    "infer_time_sec": infer_time,
                }
                per_seed_rows.append(row)

                # False-negative profile analysis on locked test set for primary baselines
                if model_name in ("CategoricalNB", "LogisticRegression"):
                    pred = (test_prob >= thr).astype(np.int64)
                    fn_mask = (y_test == 1) & (pred == 0)
                    tp_mask = (y_test == 1) & (pred == 1)
                    if fn_mask.sum() > 0 and tp_mask.sum() > 0:
                        profile: dict[str, object] = {
                            "seed": int(seed),
                            "model": model_name,
                            "threshold_mode": mode,
                            "threshold": float(thr),
                            "fn_count": int(fn_mask.sum()),
                            "tp_count": int(tp_mask.sum()),
                            "fn_rate_pct": float(fn_mask.sum() / (fn_mask.sum() + tp_mask.sum()) * 100.0),
                        }
                        for feat in ERROR_PROFILE_FEATURES:
                            vals = X_test[feat].to_numpy(dtype=float)
                            profile[f"fn_{feat}_mean"] = float(vals[fn_mask].mean())
                            profile[f"tp_{feat}_mean"] = float(vals[tp_mask].mean())
                        fn_rows.append(profile)

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "per_seed_results.csv", index=False)

    summary_df = summarize_results(per_seed_df, group_cols=("model", "threshold_mode"))
    summary_df.to_csv(out_dir / "summary_results.csv", index=False)

    fn_seed_df = pd.DataFrame(fn_rows)
    fn_seed_df.to_csv(out_dir / "fn_error_analysis_per_seed.csv", index=False)

    # Aggregate FN error analysis (mean ± std across seeds)
    agg_cols = ["threshold", "fn_count", "tp_count", "fn_rate_pct"]
    for feat in ERROR_PROFILE_FEATURES:
        agg_cols.extend([f"fn_{feat}_mean", f"tp_{feat}_mean"])
    fn_agg_rows: list[dict[str, object]] = []
    for (m_name, t_mode), grp in fn_seed_df.groupby(["model", "threshold_mode"], sort=False):
        r: dict[str, object] = {"model": m_name, "threshold_mode": t_mode, "n_seeds": int(len(grp))}
        for c in agg_cols:
            vals = grp[c].to_numpy(dtype=float)
            r[f"{c}_mean"] = float(vals.mean())
            r[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        fn_agg_rows.append(r)
    fn_summary_df = pd.DataFrame(fn_agg_rows)
    fn_summary_df.to_csv(out_dir / "fn_error_analysis.csv", index=False)

    metadata = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "seaborn_version": sns.__version__,
        "seeds": list(seeds),
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "split_sizes": split_sizes,
        "ece_n_bins": ECE_N_BINS,
        "models": list(MODEL_ORDER),
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    assert y_test_ref is not None
    plot_pr_roc_curves(y_test_ref, probs_ref, summary_df, figures_dir / "baseline_pr_roc_curves.png")
    plot_reliability_diagram(y_test_ref, probs_ref, summary_df, figures_dir / "baseline_reliability_diagram.png")
    plot_metrics_comparison(summary_df, figures_dir / "baseline_metrics_comparison.png")

    return per_seed_df, summary_df, fn_summary_df
