"""Load best registered model, run SHAP explanation, gate on RMSE threshold."""

import json
import logging
import yaml
import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    params = load_params()
    ep = params["evaluate"]
    fp = params["featurize"]

    with open("models/run_meta.json") as f:
        meta = json.load(f)

    run_id = meta["run_id"]
    test_rmse = meta["test_rmse"]

    log.info("Evaluating run %s  RMSE=%.2f  threshold=%.2f", run_id, test_rmse, ep["rmse_threshold"])

    if test_rmse > ep["rmse_threshold"]:
        raise RuntimeError(
            f"Model RMSE ₹{test_rmse:,.0f} exceeds threshold ₹{ep['rmse_threshold']:,}. "
            "Refusing to promote."
        )

    log.info("RMSE gate passed.")

    # Load model from MLflow
    model_uri = f"runs:/{run_id}/{ep['artifact_path']}"
    model = mlflow.xgboost.load_model(model_uri)

    # SHAP analysis on test set
    test = pd.read_parquet("data/processed/test.parquet")
    X_test = test.drop(columns=[fp["target_col"]])

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    Path("models/plots").mkdir(parents=True, exist_ok=True)

    # Summary plot
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig("models/plots/shap_summary.png", dpi=150)
    plt.close()

    # Bar plot
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig("models/plots/shap_bar.png", dpi=150)
    plt.close()

    # Dependence plot for top feature
    top_feat = X_test.columns[np.abs(shap_values).mean(axis=0).argmax()]
    shap.dependence_plot(top_feat, shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(f"models/plots/shap_dep_{top_feat}.png", dpi=150)
    plt.close()

    # Log SHAP artifacts back to same run
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifacts("models/plots", artifact_path="shap")
        mlflow.log_metric("shap_top_feature_mean_abs", float(np.abs(shap_values).mean(axis=0).max()))

    # Transition model to Production stage
    client = mlflow.tracking.MlflowClient()
    model_name = params["train"]["model_name"]
    versions = client.get_latest_versions(model_name, stages=["None", "Staging"])
    for mv in versions:
        if mv.run_id == run_id:
            client.transition_model_version_stage(model_name, mv.version, stage="Production")
            log.info("Model '%s' v%s promoted to Production.", model_name, mv.version)
            break

    log.info("Evaluation complete.")


if __name__ == "__main__":
    main()
