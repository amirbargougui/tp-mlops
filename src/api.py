from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Students Classification API")

# Charger le modèle entraîné
model = joblib.load("models/model.pkl")


@app.get("/")
def home():
    return {"message": "Students Classification API is running"}


@app.post("/predict")
def predict(hours_studied: float, sleep_hours: float):

    data = pd.DataFrame([{
        "hours_studied": hours_studied,
        "sleep_hours": sleep_hours
    }])

    prediction = model.predict(data)

    return {
        "prediction": int(prediction[0])
    }
