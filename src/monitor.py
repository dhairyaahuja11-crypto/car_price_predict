"""Evidently drift detection + Prometheus metrics push."""

import logging
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.metrics import (
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnDriftMetric,
)
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PUSHGATEWAY_URL = "http://localhost:9091"
REPORT_DIR = Path("monitoring/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def build_report(reference: pd.DataFrame, current: pd.DataFrame, target_col: str) -> Report:
    col_map = ColumnMapping(target=target_col, numerical_features=list(reference.select_dtypes("number").columns))
    report = Report(
        metrics=[
            DataDriftPreset(),
            DatasetDriftMetric(),
            DatasetMissingValuesMetric(),
        ]
    )
    report.run(reference_data=reference, current_data=current, column_mapping=col_map)
    return report


def push_metrics(share_drifted: float, n_drifted: int, n_total: int) -> None:
    registry = CollectorRegistry()
    g_share = Gauge("car_price_drift_share", "Share of drifted features", registry=registry)
    g_count = Gauge("car_price_drifted_features", "Number of drifted features", registry=registry)
    g_total = Gauge("car_price_total_features", "Total number of features", registry=registry)
    g_share.set(share_drifted)
    g_count.set(n_drifted)
    g_total.set(n_total)
    try:
        push_to_gateway(PUSHGATEWAY_URL, job="used_car_pricer_monitor", registry=registry)
        log.info("Metrics pushed to Prometheus Pushgateway.")
    except Exception as e:
        log.warning("Could not push metrics (Pushgateway not reachable): %s", e)


def run_drift_check(current_path: str, threshold: float = 0.15) -> dict:
    reference = pd.read_parquet("data/processed/reference.parquet")

    if not Path(current_path).exists():
        log.warning("Current data not found at %s — using test split as proxy.", current_path)
        current = pd.read_parquet("data/processed/test.parquet")
        # drop target if present
        if "selling_price" in current.columns:
            current = current.drop(columns=["selling_price"])
    else:
        current = pd.read_parquet(current_path)

    # Align columns
    common = [c for c in reference.columns if c in current.columns]
    reference = reference[common]
    current = current[common]

    report = build_report(reference, current, target_col=None)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = REPORT_DIR / f"drift_report_{ts}.html"
    json_path = REPORT_DIR / f"drift_report_{ts}.json"
    report.save_html(str(html_path))
    report.save_json(str(json_path))
    log.info("Drift report saved: %s", html_path)

    result = report.as_dict()
    drift_metric = next(
        (m for m in result["metrics"] if m["metric"] == "DatasetDriftMetric"), None
    )

    share_drifted = 0.0
    n_drifted = 0
    n_total = len(common)
    drift_detected = False

    if drift_metric:
        share_drifted = drift_metric["result"].get("share_of_drifted_columns", 0.0)
        n_drifted = drift_metric["result"].get("number_of_drifted_columns", 0)
        drift_detected = share_drifted >= threshold

    push_metrics(share_drifted, n_drifted, n_total)

    summary = {
        "timestamp": ts,
        "drift_detected": drift_detected,
        "share_drifted": share_drifted,
        "n_drifted": n_drifted,
        "n_total": n_total,
        "threshold": threshold,
        "html_report": str(html_path),
    }

    with open(REPORT_DIR / "latest_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if drift_detected:
        log.warning(
            "DATA DRIFT DETECTED: %.1f%% of features drifted (threshold %.1f%%)",
            share_drifted * 100,
            threshold * 100,
        )
    else:
        log.info("No significant drift detected (%.1f%% features drifted).", share_drifted * 100)

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="data/processed/current.parquet", help="Path to current batch data")
    parser.add_argument("--threshold", type=float, default=0.15, help="Drift share threshold (0-1)")
    args = parser.parse_args()

    summary = run_drift_check(args.current, args.threshold)
    print(json.dumps(summary, indent=2))
