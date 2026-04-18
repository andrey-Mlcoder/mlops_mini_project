import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import joblib
import tempfile
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from .config import config


def load_data():
    # Загрузка данных из dvc
    project_dir = Path(__file__).resolve().parent.parent.parent
    os.chdir(project_dir)
    result = os.system("dvc pull")
    if result != 0:
        raise Exception("DVC pull failed")
    data_path = project_dir / 'data' / 'winequality-red.csv'
    df = pd.read_csv(data_path)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        df.to_json(f.name, orient='split')
    return f.name

def train_model(**context):
    # Обучение лучшей модели на данных
    ti = context['ti']
    json_data = ti.xcom_pull(task_ids='load_data')
    df = pd.read_json(json_data, orient='split')
    Path(json_data).unlink(missing_ok=True)
    X = df.drop('quality', axis=1)
    y = df['quality']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=config['test_size'],
                                                        random_state=config['random_state'])
    model = RandomForestRegressor(
        max_depth=config['max_depth'],
        n_estimators=config['n_estimators'],
        random_state=config['random_state']
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = ((y_test - y_pred) ** 2).mean()
    mae = mean_absolute_error(y_test, y_pred)
    with tempfile.NamedTemporaryFile(mode='wb', suffix='.pkl', delete=False) as f:
        joblib.dump(model, f.name)
        context['ti'].xcom_push(key='model_path', value=f.name)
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
    model = joblib.load(model_path)
    joblib.dump(model, './wine_quality_model.pkl')
    with open('./model_metrics.json', 'w') as f:
        json.dump(metrics, f)
    Path(model_path).unlink(missing_ok=True)
    os.system("dvc add wine_quality_model.pkl model_metrics.json")
    result = os.system("dvc push")
    if result != 0:
        raise Exception("DVC push failed")
    print("Сохранение модели")