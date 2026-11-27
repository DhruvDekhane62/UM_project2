"""Shared configuration, constants, and paths for the Bank Churn project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "European_Bank.csv"
RAW_DATA_FALLBACK = PROJECT_ROOT / "European_Bank.csv"

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "Exited"
DROP_COLS = ["CustomerId", "Surname", "Year"]

CATEGORICAL_FEATURES = ["Geography", "Gender"]
NUMERIC_RAW_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
ENGINEERED_FEATURES = [
    "BalanceSalaryRatio",
    "ProductDensity",
    "EngagementProduct",
    "AgeTenure",
]
NUMERIC_ALL_FEATURES = NUMERIC_RAW_FEATURES + ENGINEERED_FEATURES
RAW_INPUT_COLUMNS = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

VALID_GEOGRAPHIES = ["France", "Spain", "Germany"]
VALID_GENDERS = ["Female", "Male"]


def ensure_directories() -> None:
    """Create output directories if they do not yet exist."""
    for path in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, METRICS_DIR, NOTEBOOKS_DIR):
        path.mkdir(parents=True, exist_ok=True)
