import json
import os
import yaml
import pandas as pd

def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    data_path = params["data"]["path"]
    target = params["data"]["target"]

    required_columns = [
        "hours_studied",
        "sleep_hours",
        target
    ]

    data = pd.read_csv(data_path)

    missing_columns = set(required_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    data = data[required_columns]

    if data.isnull().sum().any():
        raise ValueError("Dataset contains missing values")

    if not data.apply(
        lambda col: pd.api.types.is_numeric_dtype(col)
    ).all():
        raise ValueError("All columns must be numeric")

    if not data[target].isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 or 1")

    if (data[["hours_studied", "sleep_hours"]] < 0).any().any():
        raise ValueError("Features must be non-negative")

    os.makedirs("reports", exist_ok=True)

    report = {
        "status": "passed",
        "rows": len(data),
        "columns": required_columns,
        "missing_values": 0
    }

    with open("reports/validation_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("Data validation passed successfully!")
    print(f"Number of rows: {len(data)}")

if __name__ == "__main__":
    main()
