import os
import json
import yaml
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    data = pd.read_csv(params["data"]["path"])

    if params["data"]["include_production"]:
        production = pd.read_csv("data/production.csv")
        data = pd.concat([data, production], ignore_index=True)
        print(f"Production data added: {len(production)} rows")

    X = data[["hours_studied", "sleep_hours"]]
    y = data[params["data"]["target"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y
    )

    model = LogisticRegression(
        max_iter=params["model"]["max_iter"]
    )

    with mlflow.start_run():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0)
        }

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

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(model, "models/model.pkl")

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Model metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    gate = params["quality_gate"]

    if (
        metrics["accuracy"] < gate["min_accuracy"]
        or metrics["recall"] < gate["min_recall"]
    ):
        raise ValueError("QUALITY GATE FAILED")

    print("QUALITY GATE PASSED")


if __name__ == "__main__":
    main()
