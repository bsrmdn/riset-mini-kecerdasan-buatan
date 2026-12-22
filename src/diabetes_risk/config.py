"""Project paths, constants, feature definitions, and experimental defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "dataset" / "diabetes_012_health_indicators_BRFSS2015.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR = OUTPUTS_DIR / "eda"
BASELINE_OUTPUT_DIR = OUTPUTS_DIR / "baselines"
BN_OUTPUT_DIR = OUTPUTS_DIR / "bayesian_network"
MLP_OUTPUT_DIR = OUTPUTS_DIR / "mlp"
COMPARISON_OUTPUT_DIR = OUTPUTS_DIR / "comparison"
FIGURES_DIR = OUTPUTS_DIR / "figures"

TARGET_RAW = "Diabetes_012"
TARGET_BINARY = "Diabetes_binary"

BINARY_FEATURES: tuple[str, ...] = (
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
)

ORDINAL_FEATURES: tuple[str, ...] = (
    "GenHlth",
    "Age",
    "Education",
    "Income",
)

CONTINUOUS_FEATURES: tuple[str, ...] = (
    "BMI",
    "MentHlth",
    "PhysHlth",
)

DISCRETE_FEATURES: tuple[str, ...] = BINARY_FEATURES + ORDINAL_FEATURES
ALL_FEATURES: tuple[str, ...] = (
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
)

# WHO BMI categories: <18.5, [18.5, 25), [25, 30), [30, 35), >=35
BMI_BIN_EDGES: tuple[float, ...] = (18.5, 25.0, 30.0, 35.0)
BMI_BIN_LABELS: tuple[str, ...] = (
    "<18.5 (Underweight)",
    "18.5-24.9 (Normal)",
    "25.0-29.9 (Overweight)",
    "30.0-34.9 (Obesity I)",
    ">=35.0 (Obesity II+)",
)

# Clinical day-count bins for MentHlth and PhysHlth: 0, 1-7, 8-14, 15-30
DAYS_BIN_EDGES: tuple[float, ...] = (0.0, 7.0, 14.0)
DAYS_BIN_LABELS: tuple[str, ...] = (
    "0 days",
    "1-7 days",
    "8-14 days",
    "15-30 days",
)

# Experimental protocol (locked across baselines, BN, and PyTorch MLP)
SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2026)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
ECE_N_BINS = 15

EXPECTED_ROWS = 253_680
EXPECTED_COLS = 22
