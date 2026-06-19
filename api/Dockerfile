FROM python:3.11-slim

WORKDIR /app

# Install system deps for XGBoost & LightGBM builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY api/ api/
COPY models/ models/
COPY params.yaml .

ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_NAME=UsedCarPricer
ENV MODEL_STAGE=Production
ENV ENCODERS_PATH=models/encoders.pkl
ENV FEATURE_COLS_PATH=models/feature_cols.json

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
