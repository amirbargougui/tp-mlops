
from fastapi import FastAPI, Query
import joblib
import pandas as pd
import os
import csv
from datetime import datetime

app = FastAPI(title="Students Classification API")

model = joblib.load("models/model.pkl")

LOG_PATH = "logs/predictions.csv"
prediction_count = 0


@app.get("/")
def home():
    return {"message": "Students Classification API is running"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Students Classification API"
    }

@app.get("/metrics")
def metrics():
    return {"prediction_count": prediction_count}


@app.post("/predict")
def predict(
    hours_studied: float = Query(..., ge=0),
    sleep_hours: float = Query(..., ge=0)
):
    global prediction_count

    data = pd.DataFrame([{
        "hours_studied": hours_studied,
        "sleep_hours": sleep_hours
    }])

    prediction = int(model.predict(data)[0])

    os.makedirs("logs", exist_ok=True)
    file_exists = os.path.isfile(LOG_PATH)

    with open(LOG_PATH, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "hours_studied",
                "sleep_hours",
                "prediction"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            hours_studied,
            sleep_hours,
            prediction
        ])

    prediction_count += 1

    return {"prediction": prediction}
