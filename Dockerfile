FROM apache/airflow:2.9.2-python3.10
COPY ../requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
RUN pip install dvc[s3]
ENV PYTHONPATH="${PYTHONPATH}:/app"