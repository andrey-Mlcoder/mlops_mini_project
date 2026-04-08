from datetime import timedelta, datetime
from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2026, 4, 7),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'ml_pipeline',
    default_args=default_args,
    description='DAG to ML Pipeline',
    schedule_interval=timedelta(days=1),
    catchup=False,
)

def load_data():
    # Теперь загружаем реальные данные
    import pandas as pd
    return pd.read_csv('data/wine_quality.csv')

def train_model(data):
    # И модель пока не обучаем
    print("Представим, что тут обучилась модель...")
    return "Обучение прошло успешно"

def load_model():
    # Сохранение модели
    print("Сохранение модели")
    return "path/to/model.pkl"

load_data_task = PythonOperator(
    task_id='load_data',
    python_callable=load_data,
    dag=dag,
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    op_kwargs={'data': load_data()},
    dag=dag,
)

load_model_task = PythonOperator(
    task_id='load_model',
    python_callable=load_model,
    dag=dag,
)

load_data_task >> train_model_task >> load_model_task