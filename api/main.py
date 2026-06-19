"""FastAPI app: prediction endpoint + health + Prometheus metrics."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from api.schemas import CarFeatures, PredictionResponse, HealthResponse
from api.model_loader import get_loader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Prometheus instruments
REQUEST_COUNT = Counter("predict_requests_total", "Total prediction requests", ["status"])
REQUEST_LATENCY = Histogram(
    "predict_latency_seconds",
    "Prediction latency",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
PREDICTION_VALUE = Histogram(
    "predicted_price_inr",
    "Distribution of predicted prices",
    buckets=[50_000, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loader = get_loader()
    try:
        loader.load()
    except Exception as e:
        log.error("Model load failed: %s", e)
    yield


app = FastAPI(
    title="Used Car Price Estimator",
    description="XGBoost model trained on CarDekho data. Registered in MLflow.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health():
    loader = get_loader()
    return HealthResponse(
        status="ok",
        model_loaded=loader.model is not None,
        model_version=loader.model_version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarFeatures):
    loader = get_loader()
    if loader.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    start = time.perf_counter()
    try:
        price = loader.predict(car.dict())
        REQUEST_COUNT.labels(status="success").inc()
        PREDICTION_VALUE.observe(price)
        return PredictionResponse(
            predicted_price_inr=price,
            model_version=loader.model_version,
            run_id=loader.run_id,
        )
    except Exception as e:
        REQUEST_COUNT.labels(status="error").inc()
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_LATENCY.observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
