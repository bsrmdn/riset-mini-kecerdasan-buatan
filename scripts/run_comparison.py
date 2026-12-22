"""CLI script to run unified cross-paradigm comparison & statistical tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.comparison import run_comparison


def main() -> None:
    print("Running unified comparison, paired statistical tests, and plots...")
    summary_df, stats_df, _ = run_comparison()
    cols = [
        "model",
        "threshold_mode",
        "macro_f1_fmt",
        "pr_auc_fmt",
        "roc_auc_fmt",
        "recall_pos_fmt",
        "brier_score_fmt",
        "ece_fmt",
    ]
    print(summary_df[cols].to_string(index=False))
    print("\nKey paired statistical tests (t-test across 5 seeds):")
    print(
        stats_df[["model_a", "model_b", "metric", "delta_a_minus_b", "cohens_dz", "t_pvalue", "sig_p05"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
