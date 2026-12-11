import json
import os
import pandas as pd

DATA_PATH = "data/students.csv"
REPORT_PATH = "reports/validation_report.json"

REQUIRED_COLUMNS = [
    "hours_studied",
    "sleep_hours",
    "passed"
]


def validate_data():
    data = pd.read_csv(DATA_PATH)

    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    data = data[REQUIRED_COLUMNS]

    if data.isnull().sum().any():
        raise ValueError("Dataset contains missing values")

    if not data.apply(lambda col: pd.api.types.is_numeric_dtype(col)).all():
        raise ValueError("All columns must be numeric")

    if not data["passed"].isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 or 1")

    if (data[["hours_studied", "sleep_hours"]] < 0).any().any():
        raise ValueError("Study and sleep hours must be non-negative")

    os.makedirs("reports", exist_ok=True)

    report = {
        "status": "passed",
        "rows": len(data),
        "columns": REQUIRED_COLUMNS,
        "missing_values": 0
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(report, file, indent=4)

    print("Data validation passed successfully!")
    print(f"Number of rows: {len(data)}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    validate_data()
