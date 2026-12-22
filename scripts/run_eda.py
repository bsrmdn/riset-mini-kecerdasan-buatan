"""CLI script to run the Milestone 2 EDA pipeline."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.eda import run_eda


def main() -> None:
    overview = run_eda()
    print("EDA completed successfully.")
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
