"""Optuna HPO over XGBoost, CV scoring, MLflow tracking, model registration."""

import logging
import json
import pickle
import yaml
import mlflow
import mlflow.xgboost
import optuna
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def load_data(target_col: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train = pd.read_parquet("data/processed/train.parquet")
    test = pd.read_parquet("data/processed/test.parquet")
    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test = test.drop(columns=[target_col])
    y_test = test[target_col]
    return X_train, y_train, X_test, y_test


def make_objective(X: pd.DataFrame, y: pd.Series, space: dict, cv: int, seed: int):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", *space["n_estimators"]),
            "max_depth": trial.suggest_int("max_depth", *space["max_depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
            "subsample": trial.suggest_float("subsample", *space["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *space["colsample_bytree"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *space["reg_alpha"]),
            "reg_lambda": trial.suggest_float("reg_lambda", *space["reg_lambda"]),
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
        }
        model = xgb.XGBRegressor(**params)
        kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
        scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
        return -scores.mean()

    return objective


def main() -> None:
    params = load_params()
    tp = params["train"]
    fp = params["featurize"]

    X_train, y_train, X_test, y_test = load_data(fp["target_col"])
    log.info("Train shape: %s  Test shape: %s", X_train.shape, X_test.shape)

    mlflow.set_experiment("used-car-pricer")

    with mlflow.start_run(run_name="optuna-hpo") as run:
        mlflow.log_params({"n_trials": tp["n_trials"], "cv_folds": tp["cv_folds"]})

        study = optuna.create_study(direction="minimize", study_name="xgb-rmse")
        study.optimize(
            make_objective(X_train, y_train, tp["xgb_space"], tp["cv_folds"], tp["random_state"]),
            n_trials=tp["n_trials"],
            show_progress_bar=True,
        )

        best_params = study.best_params
        best_cv_rmse = study.best_value
        log.info("Best CV RMSE: %.2f  Params: %s", best_cv_rmse, best_params)
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_rmse", best_cv_rmse)

        # Retrain on full train set
        best_params.update({"tree_method": "hist", "random_state": tp["random_state"], "n_jobs": -1})
        final_model = xgb.XGBRegressor(**best_params)
        final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        # Evaluate on held-out test set
        y_pred = final_model.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = np.mean(np.abs(y_test - y_pred))
        mape = np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1))) * 100

        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("test_mape", mape)
        log.info("Test RMSE: %.2f  MAE: %.2f  MAPE: %.2f%%", test_rmse, test_mae, mape)

        # Log feature importances
        fi = pd.Series(final_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
        fi.to_csv("models/feature_importance.csv")
        mlflow.log_artifact("models/feature_importance.csv")

        # Log and register model
        mlflow.xgboost.log_model(
            final_model,
            artifact_path=tp["artifact_path"],
            registered_model_name=tp["model_name"],
        )
        log.info("Model registered as '%s' (run_id=%s)", tp["model_name"], run.info.run_id)

        # Persist run_id for downstream stages
        meta = {"run_id": run.info.run_id, "test_rmse": test_rmse}
        with open("models/run_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        mlflow.log_artifact("models/run_meta.json")

    log.info("Training complete.")


if __name__ == "__main__":
    main()
