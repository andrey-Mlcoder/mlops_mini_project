import subprocess
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from .config import config


PROJECT_ROOT = Path(os.getenv('PROJECT_ROOT',
                              Path(__file__).resolve().parent.parent.parent))

def load_data():
    # Загрузка данных из dvc
    data_path = PROJECT_ROOT / 'data' / 'winequality-red.csv'
    subprocess.run(['dvc', 'pull'], cwd=PROJECT_ROOT, check=True)
    return str(data_path)

def train_model(**context):
    # Обучение лучшей модели на данных
    ti = context['ti']
    data_path = ti.xcom_pull(task_ids='load_data')
    df = pd.read_csv(data_path)
    X = df.drop('quality', axis=1)
    y = df['quality']
    X_train, X_test, y_train, y_test = (
        train_test_split(X, y, test_size=config['test_size'],
        random_state=config['random_state']))
    model = RandomForestRegressor(
        max_depth=config['max_depth'],
        n_estimators=config['n_estimators'],
        random_state=config['random_state']
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = ((y_test - y_pred) ** 2).mean()
    mae = mean_absolute_error(y_test, y_pred)
    model_path = PROJECT_ROOT / "src" / "models" / "wine_quality_model.pkl"
    joblib.dump(model, model_path)
    context['ti'].xcom_push(key='model_path', value=str(model_path))
    metrics = {
        'model_type': 'RandomForestRegressor',
        'mse': mse,
        'mae': mae,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'model_params': {
            'max_depth': config['max_depth'],
            'n_estimators': config['n_estimators'],
            'random_state': config['random_state']
        },
        'timestamp': datetime.now().isoformat()
    }
    context['ti'].xcom_push(key='metrics', value=metrics)

def load_model(**context):
    # Сохранение модели в dvc
    ti = context['ti']
    model_path = ti.xcom_pull(task_ids='train_model', key='model_path')
    metrics = ti.xcom_pull(task_ids='train_model', key='metrics')
    metrics_path = Path(model_path).parent / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f)
    subprocess.run(['dvc', 'add', str(Path(model_path).relative_to(PROJECT_ROOT)),
                    str(metrics_path.relative_to(PROJECT_ROOT))],
                   cwd=PROJECT_ROOT, check=True)
    subprocess.run(['dvc', 'push'], cwd=PROJECT_ROOT, check=True)
    print("Сохранение модели")
