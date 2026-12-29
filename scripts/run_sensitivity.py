"""CLI entrypoint to run 5-seed profile-overlap & deduplicated sensitivity analysis."""

from diabetes_risk.sensitivity import run_sensitivity_experiments


def main() -> None:
    overlap_df, _, summary_df = run_sensitivity_experiments()
    print("\n=== Profile Overlap Summary (Original Stratified Splits) ===")
    print(overlap_df.to_string(index=False))
    print("\n=== Sensitivity Summary (val_tuned_f1) ===")
    cols = [
        "protocol", "model", "n_test_mean", "pos_rate_test_mean",
        "pr_auc_fmt", "roc_auc_fmt", "macro_f1_fmt", "brier_score_fmt", "ece_fmt",
    ]
    sub = summary_df[summary_df["threshold_mode"] == "val_tuned_f1"]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
