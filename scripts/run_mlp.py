"""CLI script to run 5-seed PyTorch MLP + Temperature Scaling experiments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.mlp import run_mlp_experiments


def main() -> None:
    print("Running 5-seed PyTorch MLP + Temperature Scaling experiments...")
    _, summary_df, temp_df = run_mlp_experiments()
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
    print("\nTemperature scaling summary:")
    print(temp_df[["seed", "model_raw", "temperature_T", "val_nll_before_ts", "val_nll_after_ts", "best_epoch"]].to_string(index=False))


if __name__ == "__main__":
    main()
