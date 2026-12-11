import os
import json
import pandas as pd
from scipy.stats import ks_2samp


def main():
    # Load reference and production data
    reference = pd.read_csv("data/students.csv")
    production = pd.read_csv("data/production.csv")

    features = ["hours_studied", "sleep_hours"]
    drift_results = {}

    for feature in features:
        statistic, p_value = ks_2samp(
            reference[feature],
            production[feature]
        )

        drift_detected = p_value < 0.05

        drift_results[feature] = {
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(drift_detected)
        }

        print(f"\nFeature: {feature}")
        print(f"KS statistic: {statistic:.4f}")
        print(f"P-value: {p_value:.6f}")
        print(f"Drift detected: {drift_detected}")

    # Save monitoring report
    os.makedirs("reports", exist_ok=True)

    with open("reports/drift_report.json", "w") as file:
        json.dump(drift_results, file, indent=4)

    print("\nMonitoring report saved successfully!")


if __name__ == "__main__":
    main()
