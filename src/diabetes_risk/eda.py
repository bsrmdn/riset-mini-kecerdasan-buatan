"""Exploratory Data Analysis (EDA) tables and publication-ready figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

from .config import (
    ALL_FEATURES,
    BINARY_FEATURES,
    BMI_BIN_LABELS,
    CONTINUOUS_FEATURES,
    DATASET_PATH,
    EDA_OUTPUT_DIR,
    FIGURES_DIR,
    ORDINAL_FEATURES,
    TARGET_BINARY,
)
from .data import load_dataset
from .preprocessing import bin_bmi_who

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def _feature_group(col: str) -> str:
    if col in BINARY_FEATURES:
        return "binary"
    if col in ORDINAL_FEATURES:
        return "ordinal"
    if col in CONTINUOUS_FEATURES:
        return "continuous/count"
    return "other"


def compute_dataset_overview(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_raw: pd.Series,
) -> dict[str, object]:
    """Compute exact row/class/duplicate statistics for the BRFSS 2015 dataset."""
    full_df = pd.concat([y_raw.rename("Diabetes_012"), X], axis=1)
    dup_mask = full_df.duplicated(keep="first")
    n_rows = int(len(full_df))
    n_dups = int(dup_mask.sum())

    dedup_y_bin = y_binary[~dup_mask]
    raw_counts = y_raw.value_counts().sort_index()
    bin_counts = y_binary.value_counts().sort_index()
    dedup_bin_counts = dedup_y_bin.value_counts().sort_index()

    dup_by_bin = y_binary[dup_mask].value_counts().sort_index()

    return {
        "n_rows": n_rows,
        "n_features": int(X.shape[1]),
        "n_columns_raw": int(full_df.shape[1]),
        "missing_values": int(full_df.isna().sum().sum()),
        "exact_duplicates": n_dups,
        "exact_duplicates_pct": round(n_dups / n_rows * 100.0, 2),
        "exact_duplicates_by_binary_class": {
            "0_non_diabetic": int(dup_by_bin.get(0, 0)),
            "1_at_risk": int(dup_by_bin.get(1, 0)),
        },
        "unique_rows": int(n_rows - n_dups),
        "original_3class": {
            str(int(k)): {
                "count": int(v),
                "pct": round(float(v) / n_rows * 100.0, 2),
            }
            for k, v in raw_counts.items()
        },
        "binary_target_full": {
            str(int(k)): {
                "count": int(v),
                "pct": round(float(v) / n_rows * 100.0, 2),
            }
            for k, v in bin_counts.items()
        },
        "binary_target_deduplicated": {
            str(int(k)): {
                "count": int(v),
                "pct": round(float(v) / int(n_rows - n_dups) * 100.0, 2),
            }
            for k, v in dedup_bin_counts.items()
        },
    }


def compute_feature_summary(X: pd.DataFrame, y_binary: pd.Series) -> pd.DataFrame:
    """Summarize distributions, class-conditional means, and Spearman correlations."""
    y_arr = y_binary.to_numpy(dtype=np.int64)
    neg_mask = y_arr == 0
    pos_mask = y_arr == 1

    rows: list[dict[str, object]] = []
    for col in ALL_FEATURES:
        vals = X[col].to_numpy(dtype=float)
        r_stat, p_val = spearmanr(vals, y_arr)
        rows.append(
            {
                "feature": col,
                "group": _feature_group(col),
                "nunique": int(X[col].nunique()),
                "min": float(vals.min()),
                "q25": float(np.percentile(vals, 25)),
                "median": float(np.median(vals)),
                "q75": float(np.percentile(vals, 75)),
                "max": float(vals.max()),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)),
                "mean_neg": float(vals[neg_mask].mean()),
                "mean_pos": float(vals[pos_mask].mean()),
                "spearman_r": float(r_stat),
                "spearman_p": float(p_val),
            }
        )

    return pd.DataFrame(rows)


def compute_risk_rates(X: pd.DataFrame, y_binary: pd.Series) -> pd.DataFrame:
    """Compute at-risk prevalence by binary flags, WHO BMI bins, and GenHlth."""
    rows: list[dict[str, object]] = []
    y_arr = y_binary.to_numpy(dtype=float)

    for col in BINARY_FEATURES:
        vals = X[col].to_numpy(dtype=int)
        for v in (0, 1):
            mask = vals == v
            count = int(mask.sum())
            rate = float(y_arr[mask].mean() * 100.0) if count > 0 else np.nan
            rows.append(
                {
                    "feature": col,
                    "group": "binary",
                    "stratum": f"{v}",
                    "count": count,
                    "pos_count": int(y_arr[mask].sum()),
                    "risk_rate_pct": round(rate, 2),
                }
            )

    bmi_bins = bin_bmi_who(X["BMI"])
    for idx, label in enumerate(BMI_BIN_LABELS):
        mask = bmi_bins == idx
        count = int(mask.sum())
        rows.append(
            {
                "feature": "BMI_WHO",
                "group": "who_bmi",
                "stratum": label,
                "count": count,
                "pos_count": int(y_arr[mask].sum()),
                "risk_rate_pct": round(float(y_arr[mask].mean() * 100.0), 2),
            }
        )

    gen_labels = {
        1: "1 (Excellent)",
        2: "2 (Very good)",
        3: "3 (Good)",
        4: "4 (Fair)",
        5: "5 (Poor)",
    }
    gen_vals = X["GenHlth"].to_numpy(dtype=int)
    for k, label in gen_labels.items():
        mask = gen_vals == k
        count = int(mask.sum())
        rows.append(
            {
                "feature": "GenHlth",
                "group": "ordinal",
                "stratum": label,
                "count": count,
                "pos_count": int(y_arr[mask].sum()),
                "risk_rate_pct": round(float(y_arr[mask].mean() * 100.0), 2),
            }
        )

    return pd.DataFrame(rows)


def plot_class_distribution(
    y_raw: pd.Series,
    y_binary: pd.Series,
    out_path: Path,
) -> None:
    """Plot original 3-class vs formulated binary target distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)

    raw_counts = y_raw.value_counts().sort_index()
    raw_labels = ["0: Tidak Diabetes", "1: Prediabetes", "2: Diabetes"]
    raw_colors = ["#3B75AF", "#E69F00", "#C44E52"]
    bars0 = axes[0].bar(raw_labels, raw_counts.values, color=raw_colors, edgecolor="#222222", linewidth=0.6)
    axes[0].set_title("Distribusi Kelas Asli (Diabetes_012)", fontweight="bold", pad=10)
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_ylim(0, raw_counts.max() * 1.18)
    for bar, cnt in zip(bars0, raw_counts.values):
        pct = cnt / len(y_raw) * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + raw_counts.max() * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].tick_params(axis="x", labelsize=8.5)

    bin_counts = y_binary.value_counts().sort_index()
    bin_labels = ["0: Tidak Diabetes", "1: Berisiko (1+2)"]
    bin_colors = ["#3B75AF", "#D55E00"]
    bars1 = axes[1].bar(bin_labels, bin_counts.values, color=bin_colors, width=0.55, edgecolor="#222222", linewidth=0.6)
    axes[1].set_title("Formulasi Target Biner (Diabetes_binary)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Jumlah Sampel")
    axes[1].set_ylim(0, bin_counts.max() * 1.18)
    for bar, cnt in zip(bars1, bin_counts.values):
        pct = cnt / len(y_binary) * 100.0
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + bin_counts.max() * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].tick_params(axis="x", labelsize=9)

    for ax in axes:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        sns.despine(ax=ax)

    fig.suptitle(
        "Distribusi Target Survei CDC BRFSS 2015 (n = 253.680 sampel)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_risk_rates(
    risk_df: pd.DataFrame,
    prior_pct: float,
    out_path: Path,
) -> None:
    """Plot at-risk prevalence across key binary indicators, WHO BMI, and GenHlth."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: Top binary risk indicators (0 vs 1)
    key_bin = ["HighBP", "HighChol", "DiffWalk", "HeartDiseaseorAttack", "Stroke", "PhysActivity", "Smoker"]
    bin_sub = risk_df[(risk_df["group"] == "binary") & (risk_df["feature"].isin(key_bin))]
    rate0 = [float(bin_sub[(bin_sub["feature"] == f) & (bin_sub["stratum"] == "0")]["risk_rate_pct"].iloc[0]) for f in key_bin]
    rate1 = [float(bin_sub[(bin_sub["feature"] == f) & (bin_sub["stratum"] == "1")]["risk_rate_pct"].iloc[0]) for f in key_bin]
    y_pos = np.arange(len(key_bin))
    h = 0.36
    axes[0].barh(y_pos - h / 2, rate0, height=h, color="#6C9AC4", label="Nilai = 0")
    axes[0].barh(y_pos + h / 2, rate1, height=h, color="#D55E00", label="Nilai = 1")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(key_bin, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Prevalensi Berisiko (%)")
    axes[0].set_title("A. Indikator Biner Utama", fontweight="bold", pad=8)
    axes[0].set_xlim(0, max(rate1) * 1.25)
    axes[0].axvline(prior_pct, color="#333333", linestyle="--", linewidth=0.9, label=f"Prior ({prior_pct:.2f}%)")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)
    for i, (r0, r1) in enumerate(zip(rate0, rate1)):
        axes[0].text(
            r1 + 0.6,
            i + h / 2,
            f"{r1:.1f}%",
            va="center",
            fontsize=7.5,
            color="#9E4000",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.4},
        )
        axes[0].text(
            r0 + 0.6,
            i - h / 2,
            f"{r0:.1f}%",
            va="center",
            fontsize=7.5,
            color="#2C5278",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.4},
        )

    # Panel B: WHO BMI categories
    bmi_sub = risk_df[risk_df["group"] == "who_bmi"]
    bmi_short = ["<18,5", "18,5–24,9", "25,0–29,9", "30,0–34,9", "≥35,0"]
    bars_b = axes[1].bar(bmi_short, bmi_sub["risk_rate_pct"].values, color="#E69F00", edgecolor="#222222", linewidth=0.6)
    axes[1].axhline(prior_pct, color="#333333", linestyle="--", linewidth=0.9)
    axes[1].set_title("B. Kategori BMI (WHO)", fontweight="bold", pad=8)
    axes[1].set_ylabel("Prevalensi Berisiko (%)")
    axes[1].set_xlabel("Indeks Massa Tubuh (kg/m²)")
    axes[1].set_ylim(0, bmi_sub["risk_rate_pct"].max() * 1.22)
    axes[1].tick_params(axis="x", rotation=20, labelsize=8.5)
    for bar, val in zip(bars_b, bmi_sub["risk_rate_pct"].values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}%", ha="center", fontsize=8, fontweight="bold")

    # Panel C: General Health (GenHlth)
    gen_sub = risk_df[risk_df["group"] == "ordinal"]
    gen_short = ["1\nExc.", "2\nV.Good", "3\nGood", "4\nFair", "5\nPoor"]
    bars_c = axes[2].bar(gen_short, gen_sub["risk_rate_pct"].values, color="#C44E52", edgecolor="#222222", linewidth=0.6)
    axes[2].axhline(prior_pct, color="#333333", linestyle="--", linewidth=0.9)
    axes[2].set_title("C. Persepsi Kesehatan Umum", fontweight="bold", pad=8)
    axes[2].set_ylabel("Prevalensi Berisiko (%)")
    axes[2].set_xlabel("Skala GenHlth (1=Terbaik, 5=Terburuk)")
    axes[2].set_ylim(0, gen_sub["risk_rate_pct"].max() * 1.22)
    axes[2].tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(bars_c, gen_sub["risk_rate_pct"].values):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontsize=8, fontweight="bold")

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Prevalensi Risiko Diabetes (Diabetes_binary = 1) Berdasarkan Faktor Kesehatan Utama",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(
    X: pd.DataFrame,
    y_binary: pd.Series,
    feat_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Spearman correlation with target (left) and top-feature heatmap (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.35]})

    sorted_sum = feat_summary.reindex(feat_summary["spearman_r"].abs().sort_values(ascending=True).index)
    colors = ["#C44E52" if v >= 0 else "#3B75AF" for v in sorted_sum["spearman_r"]]
    axes[0].barh(sorted_sum["feature"], sorted_sum["spearman_r"], color=colors, edgecolor="#222222", linewidth=0.35)
    axes[0].axvline(0.0, color="#222222", linewidth=0.8)
    axes[0].set_title("A. Korelasi Spearman dengan Target", fontweight="bold", pad=8)
    axes[0].set_xlabel("Koefisien Korelasi Spearman (ρ)")
    axes[0].tick_params(axis="y", labelsize=8.5)
    xlim_max = max(abs(sorted_sum["spearman_r"].min()), abs(sorted_sum["spearman_r"].max())) * 1.25
    axes[0].set_xlim(-xlim_max, xlim_max)
    sns.despine(ax=axes[0])

    top_feats = (
        feat_summary.reindex(feat_summary["spearman_r"].abs().sort_values(ascending=False).index)["feature"]
        .head(10)
        .tolist()
    )
    sub_df = pd.concat([y_binary.rename(TARGET_BINARY), X[top_feats]], axis=1)
    corr_mat = sub_df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.5,
        vmax=0.5,
        center=0.0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.2},
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=axes[1],
    )
    axes[1].set_title("B. Matriks Korelasi Top-10 Fitur & Target", fontweight="bold", pad=8)
    axes[1].set_xticklabels(
        [lbl.replace("HeartDiseaseorAttack", "HeartDisease") for lbl in corr_mat.columns],
        rotation=42,
        ha="right",
        rotation_mode="anchor",
        fontsize=8,
    )
    axes[1].set_yticklabels(
        [lbl.replace("HeartDiseaseorAttack", "HeartDisease") for lbl in corr_mat.index],
        rotation=0,
        fontsize=8,
    )

    fig.suptitle(
        "Analisis Korelasi Fitur terhadap Risiko Diabetes (Spearman, n = 253.680)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_distributions(
    X: pd.DataFrame,
    y_binary: pd.Series,
    out_path: Path,
) -> None:
    """Plot class-conditional distributions for BMI, GenHlth, Age, PhysHlth, and MentHlth."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), dpi=300)
    axes_flat = axes.ravel()

    neg = y_binary == 0
    pos = y_binary == 1
    c_neg, c_pos = "#3B75AF", "#D55E00"

    # 1. BMI histogram (clipped visually at 60 for readability while noting full max=98)
    bins_bmi = np.arange(12, 62, 2)
    axes_flat[0].hist(X.loc[neg, "BMI"], bins=bins_bmi, density=True, alpha=0.55, color=c_neg, label="Tidak Diabetes (0)")
    axes_flat[0].hist(X.loc[pos, "BMI"], bins=bins_bmi, density=True, alpha=0.55, color=c_pos, label="Berisiko (1)")
    axes_flat[0].axvline(X.loc[neg, "BMI"].mean(), color=c_neg, linestyle="--", linewidth=1.2)
    axes_flat[0].axvline(X.loc[pos, "BMI"].mean(), color=c_pos, linestyle="--", linewidth=1.2)
    axes_flat[0].set_title("BMI (ditampilkan 12–60; maks. data = 98)", fontweight="bold", fontsize=9.5)
    axes_flat[0].set_xlabel("BMI (kg/m²)")
    axes_flat[0].set_ylabel("Densitas")
    axes_flat[0].legend(fontsize=8)

    # 2. GenHlth proportions per class
    vals_g = np.arange(1, 6)
    p0_g = [(X.loc[neg, "GenHlth"] == v).mean() * 100 for v in vals_g]
    p1_g = [(X.loc[pos, "GenHlth"] == v).mean() * 100 for v in vals_g]
    w = 0.38
    axes_flat[1].bar(vals_g - w / 2, p0_g, width=w, color=c_neg, label="0")
    axes_flat[1].bar(vals_g + w / 2, p1_g, width=w, color=c_pos, label="1")
    axes_flat[1].set_xticks(vals_g)
    axes_flat[1].set_title("GenHlth (1=Excellent ... 5=Poor)", fontweight="bold", fontsize=9.5)
    axes_flat[1].set_xlabel("Skala GenHlth")
    axes_flat[1].set_ylabel("Persentase dalam Kelas (%)")

    # 3. Age proportions per class
    vals_a = np.arange(1, 14)
    p0_a = [(X.loc[neg, "Age"] == v).mean() * 100 for v in vals_a]
    p1_a = [(X.loc[pos, "Age"] == v).mean() * 100 for v in vals_a]
    axes_flat[2].plot(vals_a, p0_a, marker="o", linewidth=1.8, color=c_neg, label="0")
    axes_flat[2].plot(vals_a, p1_a, marker="s", linewidth=1.8, color=c_pos, label="1")
    axes_flat[2].set_xticks(vals_a)
    axes_flat[2].set_title("Kelompok Usia (1=18–24 ... 13=80+)", fontweight="bold", fontsize=9.5)
    axes_flat[2].set_xlabel("Kode Usia BRFSS")
    axes_flat[2].set_ylabel("Persentase dalam Kelas (%)")

    # 4. PhysHlth binned clinically
    day_edges = [-0.5, 0.5, 7.5, 14.5, 30.5]
    day_labels = ["0", "1–7", "8–14", "15–30"]
    c0_p, _ = np.histogram(X.loc[neg, "PhysHlth"], bins=day_edges)
    c1_p, _ = np.histogram(X.loc[pos, "PhysHlth"], bins=day_edges)
    xp = np.arange(4)
    axes_flat[3].bar(xp - w / 2, c0_p / c0_p.sum() * 100, width=w, color=c_neg)
    axes_flat[3].bar(xp + w / 2, c1_p / c1_p.sum() * 100, width=w, color=c_pos)
    axes_flat[3].set_xticks(xp)
    axes_flat[3].set_xticklabels(day_labels)
    axes_flat[3].set_title("PhysHlth (Hari Sakit Fisik / 30 Hari)", fontweight="bold", fontsize=9.5)
    axes_flat[3].set_xlabel("Kategori Hari")
    axes_flat[3].set_ylabel("Persentase dalam Kelas (%)")

    # 5. MentHlth binned clinically
    c0_m, _ = np.histogram(X.loc[neg, "MentHlth"], bins=day_edges)
    c1_m, _ = np.histogram(X.loc[pos, "MentHlth"], bins=day_edges)
    axes_flat[4].bar(xp - w / 2, c0_m / c0_m.sum() * 100, width=w, color=c_neg)
    axes_flat[4].bar(xp + w / 2, c1_m / c1_m.sum() * 100, width=w, color=c_pos)
    axes_flat[4].set_xticks(xp)
    axes_flat[4].set_xticklabels(day_labels)
    axes_flat[4].set_title("MentHlth (Hari Masalah Mental / 30 Hari)", fontweight="bold", fontsize=9.5)
    axes_flat[4].set_xlabel("Kategori Hari")
    axes_flat[4].set_ylabel("Persentase dalam Kelas (%)")

    # 6. Income proportions per class
    vals_i = np.arange(1, 9)
    p0_i = [(X.loc[neg, "Income"] == v).mean() * 100 for v in vals_i]
    p1_i = [(X.loc[pos, "Income"] == v).mean() * 100 for v in vals_i]
    axes_flat[5].bar(vals_i - w / 2, p0_i, width=w, color=c_neg)
    axes_flat[5].bar(vals_i + w / 2, p1_i, width=w, color=c_pos)
    axes_flat[5].set_xticks(vals_i)
    axes_flat[5].set_title("Income (1=<10 rb USD ... 8=≥75 rb USD)", fontweight="bold", fontsize=9.5)
    axes_flat[5].set_xlabel("Skala Pendapatan BRFSS")
    axes_flat[5].set_ylabel("Persentase dalam Kelas (%)")

    for ax in axes_flat:
        sns.despine(ax=ax)

    fig.suptitle(
        "Perbandingan Distribusi Fitur Numerik & Ordinal Berdasarkan Status Risiko Diabetes",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    csv_path: Path = DATASET_PATH,
    eda_dir: Path = EDA_OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, object]:
    """Execute full EDA pipeline, saving JSON/CSV summaries and 4 PNG figures."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X, y_binary, y_raw = load_dataset(csv_path)

    overview = compute_dataset_overview(X, y_binary, y_raw)
    (eda_dir / "dataset_overview.json").write_text(
        json.dumps(overview, indent=2),
        encoding="utf-8",
    )

    feat_summary = compute_feature_summary(X, y_binary)
    feat_summary.to_csv(eda_dir / "feature_summary.csv", index=False)

    risk_df = compute_risk_rates(X, y_binary)
    risk_df.to_csv(eda_dir / "risk_rate_by_feature.csv", index=False)

    plot_class_distribution(y_raw, y_binary, figures_dir / "eda_class_distribution.png")
    prior_pct = float(y_binary.mean() * 100.0)
    plot_feature_risk_rates(risk_df, prior_pct, figures_dir / "eda_feature_risk_rates.png")
    plot_correlation_heatmap(X, y_binary, feat_summary, figures_dir / "eda_correlation_heatmap.png")
    plot_numeric_distributions(X, y_binary, figures_dir / "eda_numeric_distributions.png")

    return overview
