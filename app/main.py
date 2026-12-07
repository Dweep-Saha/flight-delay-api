from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
THRESHOLD = 0.5

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
app = FastAPI(title="Flight Delay Prediction API", version="1.0")


class Flight(BaseModel):
    airline: str = Field(min_length=1, examples=["AA"])
    origin_airport: str = Field(min_length=1, examples=["JFK"])
    destination_airport: str = Field(min_length=1, examples=["LAX"])
    month: int = Field(ge=1, le=12)
    day_of_week: int = Field(ge=1, le=7)
    sched_hour: int = Field(ge=0, le=23)
    distance: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(flight: Flight):
    row = pd.DataFrame(
        [
            {
                "AIRLINE": flight.airline,
                "ORIGIN_AIRPORT": flight.origin_airport,
                "DESTINATION_AIRPORT": flight.destination_airport,
                "MONTH": flight.month,
                "DAY_OF_WEEK": flight.day_of_week,
                "SCHED_HOUR": flight.sched_hour,
                "DISTANCE": flight.distance,
            }
        ]
    )

    delay_probability = float(model.predict_proba(row)[0, 1])

    return {
        "delay_probability": round(delay_probability, 4),
        "predicted_delayed": delay_probability >= THRESHOLD,
    }