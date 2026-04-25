import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

from src.api.api import app

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture
def mock_metrics_file(tmp_path):
    metrics_data = {
        "model_type": "RandomForestRegressor",
        "mse": 0.308,
        "mae": 0.427,
        "train_size": 1279,
        "test_size": 320,
        "model_params": {"max_depth": 15, "n_estimators": 200},
        "timestamp": "2026-04-22T18:24:37.388492"
    }
    metrics_file = tmp_path / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics_data, f)
    return metrics_file

def test_health_ok_when_model_loaded(client):
    with patch('src.api.api.model', Mock()):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_health_error_when_model_missing(client):
    with patch('src.api.api.model', None):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "error", "reason": "model"}

def test_predict_valid_data(client):
    fake_model = Mock()
    fake_model.predict.return_value = [5.5]
    data = {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4
    }
    with patch('src.api.api.model', fake_model):
        response = client.post("/predict", json=data)
    assert response.status_code == 200
    assert response.json() == 5.5

def test_predict_invalid_data_missing_field(client):
    # В данных не хватает поля 'alcohol'
    invalid_data = {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56
    }
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 422

def test_predict_invalid_data_wrong_type(client):
    #Поле неверного типа – возвращается ошибка 422
    invalid_data = {
        "fixed_acidity": "not a number",
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4
    }
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 422

def test_model_info(client, mock_metrics_file):
    with patch('src.api.api.metrics_path', mock_metrics_file):
        response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "model_type" in data
    assert "mse" in data
    assert "mae" in data
