from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import ChurnModel

app = FastAPI(title="Telco Churn Predictor")
model = ChurnModel()


class CustomerFeatures(BaseModel):
    data: dict = Field(
        ...,
        description="Raw feature dict keyed by original training column names.",
    )


@app.on_event("startup")
def load_artifacts() -> None:
    model.load()


@app.get("/")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: CustomerFeatures) -> dict:
    try:
        proba = model.predict_proba(payload.data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    label = "Yes" if proba >= 0.5 else "No"
    return {
        "churn_probability": proba,
        "churn_prediction": label,
        "threshold": 0.5,
    }
