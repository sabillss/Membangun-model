import os
import json
import tempfile
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.utils import estimator_html_repr


def save_actual_vs_predicted_png(y_true, y_pred, out_path: str, title: str = "Actual vs Predicted"):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    fig = plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.5)

    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=2, label="Perfect prediction")

    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    # === MLflow setup ===
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Student Performance Prediction")

    # === Load data (preprocessed) ===
    DATA_PATH = "namadataset_prepocessing/student_performance_processed.csv"
    df = pd.read_csv(DATA_PATH)

    target_column = "G3"
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # === Split train-test ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # === Hyperparameter grid ===
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"],
    }

    # === GridSearchCV ===
    base_model = RandomForestRegressor(random_state=42)
    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )

    with mlflow.start_run(run_name="RandomForest_Tuned"):
        # ===== Train tuning =====
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_params = grid.best_params_

        # CV best score is negative MSE (because scoring neg MSE)
        cv_best_mse = -float(grid.best_score_)
        cv_best_rmse = float(np.sqrt(cv_best_mse))

        # ===== Evaluate on test =====
        y_pred = best_model.predict(X_test)

        test_mse = float(mean_squared_error(y_test, y_pred))
        test_rmse = float(np.sqrt(test_mse))
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_r2 = float(r2_score(y_test, y_pred))

        # ===== Manual logging =====
        mlflow.log_params(best_params)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("target_column", target_column)

        mlflow.log_metric("cv_best_rmse", cv_best_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("test_r2", test_r2)

        # ===== Log model =====
        mlflow.sklearn.log_model(
            best_model,
            artifact_path="model",
            signature=mlflow.models.infer_signature(X_train, best_model.predict(X_train)),
        )

        # ===== Artifacts (plot, json, estimator.html) =====
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Plot actual vs predicted
            plot_path = os.path.join(tmpdir, "actual_vs_predicted.png")
            save_actual_vs_predicted_png(
                y_true=y_test,
                y_pred=y_pred,
                out_path=plot_path,
                title="Actual vs Predicted (Student Final Grade G3)",
            )
            mlflow.log_artifact(plot_path)

            # 2) metric_info.json
            metric_info = {
                "metrics": {
                    "cv_best_rmse": cv_best_rmse,
                    "test_rmse": test_rmse,
                    "test_mae": test_mae,
                    "test_r2": test_r2,
                },
                "best_params": best_params,
                "target_column": target_column,
            }
            metric_path = os.path.join(tmpdir, "metric_info.json")
            with open(metric_path, "w", encoding="utf-8") as f:
                json.dump(metric_info, f, indent=2)
            mlflow.log_artifact(metric_path)

            # 3) estimator.html
            estimator_path = os.path.join(tmpdir, "estimator.html")
            html = estimator_html_repr(best_model)
            with open(estimator_path, "w", encoding="utf-8") as f:
                f.write(html)
            mlflow.log_artifact(estimator_path)


if __name__ == "__main__":
    main()
