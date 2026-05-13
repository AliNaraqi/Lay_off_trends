from pathlib import Path

# Resolve relative to this file so imports work from any cwd if needed
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "ai_workforce_transformation.csv"
DEFAULT_NROWS = 150_000

CATEGORICAL_FEATURES = [
    "quarter",
    "industry",
    "region",
    "department",
    "economic_condition",
    "work_model",
]

NUMERIC_FEATURES = [
    "year",
    "inflation_rate",
    "interest_rate",
    "gdp_growth",
    "ai_adoption_score",
    "automation_level",
    "employees_hired",
    "attrition_rate",
    "employee_satisfaction",
    "avg_salary",
    "revenue_growth",
    "stock_growth",
    "productivity_index",
    "innovation_score",
]

TARGET_RISK = "layoff_risk_score"
TARGET_LAYOFFS = "layoffs"
