
import os
import json
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def main():

    # 1. Load configuration
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    # 2. Load Students dataset
    data = pd.read_csv(params["data"]["path"])

    # 3. Add production data if enabled
    if params["data"]["include_production"]:
        production = pd.read_csv("data/production.csv")

        data = pd.concat(
            [data, production],
            ignore_index=True
        )

        print(f"Production data added: {len(production)} rows")

    # 4. Separate features and target
    X = data[["hours_studied", "sleep_hours"]]
    y = data[params["data"]["target"]]

    # 5. Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y
    )

    # 6. Create model
    model = LogisticRegression(
        max_iter=params["model"]["max_iter"]
    )

    # 7. Train and evaluate model
    with mlflow.start_run():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

        # 8. Log parameters and metrics in MLflow
        mlflow.log_param("model", params["model"]["type"])

        mlflow.log_param(
            "include_production",
            params["data"]["include_production"]
        )

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            name="logistic_regression_model"
        )

        # 9. Display metrics
        print("\nModel metrics:")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        # 10. Quality Gate
        gate = params["quality_gate"]

        print("\nChecking Quality Gate...")

        if (
            metrics["accuracy"] < gate["min_accuracy"]
            or metrics["recall"] < gate["min_recall"]
        ):
            raise ValueError(
                "QUALITY GATE FAILED: Model not saved!"
            )

        print("QUALITY GATE PASSED")

        # 11. Save model ONLY if Quality Gate passes
        os.makedirs("models", exist_ok=True)
        os.makedirs("reports", exist_ok=True)

        joblib.dump(model, "models/model.pkl")

        # 12. Save metrics
        with open("reports/metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        print("\nModel saved successfully!")
        print("Metrics saved successfully!")


if __name__ == "__main__":
    main()
