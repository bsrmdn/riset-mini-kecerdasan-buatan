"""Single-command runner for all Milestone 2 artifacts (EDA + 5-seed Baselines)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.baselines import run_baselines
from diabetes_risk.eda import run_eda


def main() -> None:
    print("[1/2] Running Exploratory Data Analysis (EDA)...")
    overview = run_eda()
    print(
        f"  -> Done: {overview['n_rows']} rows, {overview['n_features']} features, "
        f"{overview['missing_values']} missing, {overview['exact_duplicates']} exact duplicates."
    )

    print("[2/2] Running 4 baseline models across 5 random seeds...")
    _, summary_df, _ = run_baselines()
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
    print("All Milestone 2 outputs saved under outputs/.")


if __name__ == "__main__":
    main()
