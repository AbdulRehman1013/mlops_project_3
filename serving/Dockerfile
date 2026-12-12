FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi>=0.110.0 uvicorn>=0.29.0 pydantic>=2.6.0 scikit-learn>=1.4.0 joblib>=1.3.0

COPY serving/app.py /app/app.py
COPY artifacts/iris_model.joblib /app/artifacts/iris_model.joblib

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
