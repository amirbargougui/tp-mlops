
import os
import json
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Load dataset
    data = pd.read_csv("data/students.csv")

    # Features and target
    X = data[["hours_studied", "sleep_hours"]]
    y = data["passed"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Train model
    model = LogisticRegression(max_iter=1000)

    with mlflow.start_run():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # MLflow tracking
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("test_size", 0.3)
        mlflow.log_metric("accuracy", accuracy)

        mlflow.sklearn.log_model(
            model,
            name="logistic_regression_model"
        )

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    # Save DVC metrics
    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump({"accuracy": accuracy}, f, indent=4)

    print("Model: Logistic Regression")
    print(f"Accuracy: {accuracy:.4f}")
    print("Model saved successfully!")
    print("Metrics saved successfully!")


if __name__ == "__main__":
    main()
