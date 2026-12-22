"""Unified cross-paradigm comparison, paired statistical tests, and publication plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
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


def paired_statistical_comparison(
    df_all: pd.DataFrame,
    comparisons: tuple[tuple[str, str], ...] = STAT_COMPARISONS,
    metrics: tuple[tuple[str, str], ...] = STAT_METRICS,
) -> pd.DataFrame:
    """Compute paired t-test, Wilcoxon signed-rank, Δ, and Cohen's d_z across seeds."""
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
            mean_diff = float(diff.mean())
            std_diff = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0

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

            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "threshold_mode": mode,
                    "n_seeds": int(len(a)),
                    "mean_a": float(a.mean()),
                    "mean_b": float(b.mean()),
                    "delta_a_minus_b": mean_diff,
                    "std_diff": std_diff,
                    "cohens_dz": cohens_dz,
                    "t_stat": t_stat,
                    "t_pvalue": t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_pvalue": w_p,
                    "sig_p05": bool(t_p < 0.05),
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

    return summary_df, stats_df, fn_all
