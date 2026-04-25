import uvicorn
import os
import subprocess
import json
from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


PROJECT_ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).parent.parent.parent))
model = None
model_path = PROJECT_ROOT / "src" / "models" / "wine_quality_model.pkl"
metrics_path = PROJECT_ROOT / "src" / "models" / "metrics.json"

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

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not model_path.exists():
        subprocess.run(['dvc', 'pull'], cwd=PROJECT_ROOT, check=True)
    model = joblib.load(model_path)
    print("Модель загружена")

    yield

    print("Выключение API...")

app = FastAPI(title="Wine Quality Prediction API", lifespan=lifespan)

@app.get("/")
def root():
    return {"message": "Wine Quality Prediction API. Use /docs for documentation."}

@app.post("/predict")
def predict(data: WineFeatures) -> float:
    global model
    data_df = pd.DataFrame([data.model_dump()])
    data_df.columns = [col.replace("_", " ") for col in data_df.columns]
    prediction = model.predict(data_df)
    return prediction[0]

@app.get("/health")
def health() -> dict:
    try:
        if model is None:
            return {"status": "error", "reason": "model"}
        return {"status": "ok"}
    except Exception:
        return {"status": "error", "reason": "unknown"}

@app.get("/model-info")
def model_info() -> dict:
    if not metrics_path.exists():
        return {"status": "error", "reason": "model_metrics file not found"}
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return metrics