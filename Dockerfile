# Optional: serve the trained model in a container.
#   python -m src.pipeline              # produce models/serving_model.joblib first
#   docker build -t dengue-api .
#   docker run -p 8000:8000 dengue-api
FROM python:3.13-slim
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY src/ src/
COPY app/ app/
COPY config.yaml .
COPY models/serving_model.joblib models/serving_model.joblib
COPY data/processed/dengai_weekly.csv data/processed/dengai_weekly.csv
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
