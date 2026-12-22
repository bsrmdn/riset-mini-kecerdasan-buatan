"""CLI script to run 5-seed Bayesian Network (Hill-Climb + BIC, BDeu) experiments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.bayesian_network import run_bayesian_network


def main() -> None:
    print("Running 5-seed Bayesian Network (Hill-Climb + BIC, max_indegree=3, BDeu ess=10)...")
    _, summary_df, _, mb_df = run_bayesian_network()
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
    print("\nMarkov Blanket stability (features appearing in >=1 seed):")
    print(mb_df[mb_df["mb_count"] > 0].to_string(index=False))


if __name__ == "__main__":
    main()
