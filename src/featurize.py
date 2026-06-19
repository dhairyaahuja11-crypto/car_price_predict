"""Feature engineering: encode categoricals, add derived features, split & persist."""

import logging
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CURRENT_YEAR = 2024


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def engineer_features(df: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    df = df.copy()

    # Derived features
    df["car_age"] = CURRENT_YEAR - df["year"]
    df["km_per_year"] = df["km_driven"] / (df["car_age"].clip(lower=1))
    df["log_km_driven"] = np.log1p(df["km_driven"])

    # Drop raw year & km (replaced by derived)
    df.drop(columns=["year", "km_driven"], errors="ignore", inplace=True)

    # Label encode categoricals; save encoders for inference
    encoders: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            log.warning("Column %s not found — skipping encoding.", col)

    return df, encoders


def main() -> None:
    params = load_params()
    ing = params["ingest"]
    feat = params["featurize"]

    df = pd.read_csv(ing["raw_path"])
    log.info("Raw rows: %d", len(df))

    # Drop columns with >40% missing
    thresh = int(0.6 * len(df))
    df = df.dropna(thresh=thresh, axis=1)
    df = df.dropna(subset=[feat["target_col"]])

    df, encoders = engineer_features(df, feat["categorical_cols"])

    # Persist encoders for API inference
    enc_path = Path("models/encoders.pkl")
    enc_path.parent.mkdir(parents=True, exist_ok=True)
    with open(enc_path, "wb") as f:
        pickle.dump(encoders, f)
    log.info("Encoders saved to %s", enc_path)

    # Save feature column order (minus target) for schema enforcement
    feature_cols = [c for c in df.columns if c != feat["target_col"]]
    import json
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    # Train / test split
    X = df[feature_cols]
    y = df[feat["target_col"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ing["test_size"], random_state=ing["random_state"]
    )

    out = Path(feat["processed_path"]).parent
    out.mkdir(parents=True, exist_ok=True)

    X_train.assign(**{feat["target_col"]: y_train}).to_parquet(
        "data/processed/train.parquet", index=False
    )
    X_test.assign(**{feat["target_col"]: y_test}).to_parquet(
        "data/processed/test.parquet", index=False
    )

    # Reference dataset for Evidently drift (store training distribution)
    X_train.to_parquet("data/processed/reference.parquet", index=False)

    log.info("Featurize complete. Train: %d  Test: %d", len(X_train), len(X_test))


if __name__ == "__main__":
    main()
