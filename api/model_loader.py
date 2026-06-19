"""Load the Production-stage model + encoders from MLflow at startup."""

import json
import logging
import os
import pickle
from pathlib import Path

import mlflow.xgboost
import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "UsedCarPricer")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
CURRENT_YEAR = 2024


class ModelLoader:
    def __init__(self):
        self.model = None
        self.encoders: dict = {}
        self.feature_cols: list[str] = []
        self.model_version: str = "unknown"
        self.run_id: str = "unknown"

    def load(self) -> None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
        log.info("Loading model from %s", model_uri)
        self.model = mlflow.xgboost.load_model(model_uri)

        # Fetch version metadata
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
        if versions:
            mv = versions[0]
            self.model_version = mv.version
            self.run_id = mv.run_id

        # Load encoders & feature columns (baked into the image or mounted volume)
        enc_path = Path(os.getenv("ENCODERS_PATH", "models/encoders.pkl"))
        feat_path = Path(os.getenv("FEATURE_COLS_PATH", "models/feature_cols.json"))

        if enc_path.exists():
            with open(enc_path, "rb") as f:
                self.encoders = pickle.load(f)
        if feat_path.exists():
            with open(feat_path) as f:
                self.feature_cols = json.load(f)

        log.info("Model v%s loaded (run_id=%s).", self.model_version, self.run_id)

    def preprocess(self, raw: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw])
        df["car_age"] = CURRENT_YEAR - df["year"]
        df["km_per_year"] = df["km_driven"] / df["car_age"].clip(lower=1)
        df["log_km_driven"] = np.log1p(df["km_driven"])
        df.drop(columns=["year", "km_driven"], errors="ignore", inplace=True)

        for col, le in self.encoders.items():
            if col in df.columns:
                val = df[col].astype(str)
                known = set(le.classes_)
                df[col] = val.apply(lambda x: le.transform([x])[0] if x in known else -1)

        # Align columns, fill missing with 0
        if self.feature_cols:
            for c in self.feature_cols:
                if c not in df.columns:
                    df[c] = 0
            df = df[self.feature_cols]

        return df

    def predict(self, raw: dict) -> float:
        X = self.preprocess(raw)
        return float(self.model.predict(X)[0])


# Singleton
_loader = ModelLoader()


def get_loader() -> ModelLoader:
    return _loader
