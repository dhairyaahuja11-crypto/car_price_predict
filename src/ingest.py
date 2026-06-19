"""Download CarDekho dataset from Kaggle and run Great Expectations validation."""

import os
import logging
import yaml
import pandas as pd
import great_expectations as ge
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def download_dataset(dataset_name: str, raw_path: str) -> None:
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    if Path(raw_path).exists():
        log.info("Raw data already exists, skipping download.")
        return
    log.info("Downloading dataset from Kaggle: %s", dataset_name)
    os.system(f"kaggle datasets download -d {dataset_name} --unzip -p data/raw/")
    # CarDekho may unzip as 'car data.csv' or 'CAR DETAILS FROM CAR DEKHO.csv'
    for candidate in Path("data/raw").glob("*.csv"):
        if candidate.name != Path(raw_path).name:
            candidate.rename(raw_path)
            break
    log.info("Dataset saved to %s", raw_path)


def validate(df: pd.DataFrame) -> None:
    gdf = ge.from_pandas(df)

    results = []
    results.append(gdf.expect_column_to_exist("year"))
    results.append(gdf.expect_column_to_exist("selling_price"))
    results.append(gdf.expect_column_to_exist("km_driven"))
    results.append(gdf.expect_column_values_to_not_be_null("selling_price"))
    results.append(gdf.expect_column_values_to_not_be_null("year"))
    results.append(
        gdf.expect_column_values_to_be_between("selling_price", min_value=1000, max_value=10_000_000)
    )
    results.append(
        gdf.expect_column_values_to_be_between("year", min_value=1990, max_value=2030)
    )
    results.append(
        gdf.expect_column_values_to_be_between("km_driven", min_value=0, max_value=1_000_000)
    )

    failures = [r for r in results if not r["success"]]
    if failures:
        for f in failures:
            log.error("Expectation failed: %s", f["expectation_config"]["expectation_type"])
        raise ValueError(f"{len(failures)} Great Expectations checks failed — see logs.")

    log.info("All Great Expectations checks passed (%d checks).", len(results))

    Path("data/validation").mkdir(parents=True, exist_ok=True)
    summary = {"total": len(results), "passed": len(results) - len(failures), "failed": len(failures)}
    import json
    with open("data/validation/ge_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    params = load_params()["ingest"]
    download_dataset(params["dataset_name"], params["raw_path"])

    df = pd.read_csv(params["raw_path"])
    log.info("Loaded %d rows × %d cols", *df.shape)

    # Normalise column names: strip whitespace, lowercase
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # CarDekho column aliases
    rename_map = {
        "name": "Car_Name",
        "fuel": "fuel",
        "seller_type": "seller_type",
        "transmission": "transmission",
        "owner": "owner",
    }
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)

    validate(df)
    df.to_csv(params["raw_path"], index=False)
    log.info("Ingest complete. Rows: %d", len(df))


if __name__ == "__main__":
    main()
