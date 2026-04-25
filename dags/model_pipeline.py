import sys
from pathlib import Path
from datetime import timedelta, datetime
from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.models.model_scripts_for_dag import load_data, train_model, load_model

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

load_data_task = PythonOperator(
    task_id='load_data',
    python_callable=load_data,
    provide_context=True,
    dag=dag,
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    provide_context=True,
    dag=dag,
)

load_model_task = PythonOperator(
    task_id='load_model',
    python_callable=load_model,
    provide_context=True,
    dag=dag,
)

load_data_task >> train_model_task >> load_model_task
