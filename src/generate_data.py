import os
import yaml
import pandas as pd
import numpy as np

def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    n_samples = params["data"]["n_samples"]
    random_state = params["data"]["random_state"]

    np.random.seed(random_state)

    hours_studied = np.random.randint(1, 15, n_samples)
    sleep_hours = np.random.randint(3, 10, n_samples)

    passed = (
        (hours_studied * 0.7 + sleep_hours * 0.3) >= 7
    ).astype(int)

    data = pd.DataFrame({
        "hours_studied": hours_studied,
        "sleep_hours": sleep_hours,
        "passed": passed
    })

    os.makedirs("data", exist_ok=True)
    data.to_csv(params["data"]["path"], index=False)

    print(f"Dataset generated: {len(data)} rows")
    print(data.head())

if __name__ == "__main__":
    main()
