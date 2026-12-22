"""CLI script to run the Milestone 2 5-seed baseline suite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.baselines import run_baselines


def main() -> None:
    _, summary_df, _ = run_baselines()
    print("Baseline 5-seed experiments completed successfully.")
    cols = [
        "model",
        "threshold_mode",
        "threshold_fmt",
        "macro_f1_fmt",
        "pr_auc_fmt",
        "roc_auc_fmt",
        "recall_pos_fmt",
        "brier_score_fmt",
        "ece_fmt",
    ]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
