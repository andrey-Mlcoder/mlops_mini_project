import uvicorn
import os
import json
from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


model = None
model_path = Path(__file__).parent.parent / "models" / "wine_quality_model.pkl"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not model_path.exists():
        os.system("dvc pull")
    model = joblib.load(model_path)
    print("Модель загружена")

    yield

    print("Выключение API...")

class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

app = FastAPI(title="Wine Quality Prediction API")

@app.post("/predict")
def predict(data: WineFeatures) -> float:
    global model
    data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(data)
    return prediction

@app.get("/health")
def health() -> dict:
    try:
        if model is None:
            return {"status": "error", "reason": "model"}
        else:
            test_data = pd.DataFrame([{
                'fixed_acidity': 7.4,
                'volatile_acidity': 0.7,
                'citric_acid': 0.0,
                'residual_sugar': 1.9,
                'chlorides': 0.076,
                'free_sulfur_dioxide': 11.0,
                'total_sulfur_dioxide': 34.0,
                'density': 0.9978,
                'pH': 3.51,
                'sulphates': 0.56,
                'alcohol': 9.4
            }])
            prediction = model.predict(test_data)
            print(prediction)
            return {"status": "ok"}
    except:
        return {"status": "error", "reason": "unknown"}

@app.get("/model-info")
def model_info() -> dict:
    metrics_path = Path(__file__).parent.parent / "models" / "model_metrics.json"
    if not metrics_path.exists():
        return {"status": "error", "reason": "model_metrics file not found"}
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return metrics