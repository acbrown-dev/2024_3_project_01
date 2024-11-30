import sys
import os
from datetime import datetime
from pathlib import Path


sys.path.append(str(Path(__file__).resolve().parent.parent));

from utils.constants import HOME_DIR

from airflow import DAG
from airflow.operators.python import PythonOperator
from pipelines.kaggle_fetch import fetch_data

file_date = datetime.today().strftime("%Y-%m-%d")

default_args = {
    'owner': 'Jonathan',
    'start_date': datetime(2024, 11, 1)
}

dag = DAG(
    dag_id='etl_kaggle_pipeline',
    default_args=default_args,
    schedule_interval='@monthly',
    catchup=False,
    tags=['kaggle', 'etl']
)

ext_and_upload = PythonOperator(
    task_id='kaggle_extract_and_upload',
    python_callable=fetch_data,
    op_kwargs={
    },
    dag=dag
)

ext_and_upload