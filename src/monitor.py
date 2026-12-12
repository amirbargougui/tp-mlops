import os
import json
import subprocess
import sys
import pandas as pd
from scipy.stats import ks_2samp


def main():
    reference = pd.read_csv("data/students.csv")
    production = pd.read_csv("data/production.csv")

    features = ["hours_studied", "sleep_hours"]
    drift_results = {}
    any_drift = False

    for feature in features:
        statistic, p_value = ks_2samp(
            reference[feature],
            production[feature]
        )

        drift_detected = p_value < 0.05
        any_drift = any_drift or drift_detected

        drift_results[feature] = {
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(drift_detected)
        }

        print(f"\nFeature: {feature}")
        print(f"KS statistic: {statistic:.4f}")
        print(f"P-value: {p_value:.6f}")
        print(f"Drift detected: {drift_detected}")

    os.makedirs("reports", exist_ok=True)

    with open("reports/drift_report.json", "w") as file:
        json.dump(drift_results, file, indent=4)

    if any_drift:
        print("\nDATA DRIFT DETECTED!")
        print("Starting automatic model retraining...")

        subprocess.run(
            [sys.executable, "src/train.py"],
            check=True
        )

        print("Automatic retraining completed!")

    else:
        print("\nNo drift detected. Retraining not required.")


if __name__ == "__main__":
    main()
