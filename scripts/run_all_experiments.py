"""Single-command runner for the full research pipeline (EDA -> Baselines -> BN -> MLP -> Comparison)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.baselines import run_baselines
from diabetes_risk.bayesian_network import run_bayesian_network
from diabetes_risk.comparison import run_comparison
from diabetes_risk.eda import run_eda
from diabetes_risk.mlp import run_mlp_experiments


def main() -> None:
    print("[1/5] Running EDA...")
    run_eda()
    print("[2/5] Running 4 baselines across 5 seeds...")
    run_baselines()
    print("[3/5] Running Bayesian Network (Hill-Climb + BIC, BDeu) across 5 seeds...")
    run_bayesian_network()
    print("[4/5] Running PyTorch MLP (+ pos_weight ablation & Temperature Scaling) across 5 seeds...")
    run_mlp_experiments()
    print("[5/5] Running unified comparison, paired statistical tests, and plots...")
    run_comparison()
    print("All outputs saved under outputs/.")


if __name__ == "__main__":
    main()
