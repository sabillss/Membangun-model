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
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
from sklearn.utils import estimator_html_repr


def grade_to_class(g: float) -> int:
    if g < 10:
        return 0
    elif g < 15:
        return 1
    return 2


def save_confusion_matrix_png(y_true_cls, y_pred_cls, out_path: str, title: str = "Confusion Matrix"):
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1, 2])

    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.xticks([0, 1, 2], ["Low", "Medium", "High"])
    plt.yticks([0, 1, 2], ["Low", "Medium", "High"])

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    # === MLflow setup ===
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Student Performance Prediction")

    # === Load data ===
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

    # === Tuning (GridSearchCV) ===
    base_model = RandomForestRegressor(random_state=42)
    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=1
    )

    with mlflow.start_run(run_name="RF_Tuned"):
        # ===== Train tuning =====
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_params = grid.best_params_

        # CV score is negative MSE (because scoring neg MSE)
        cv_best_mse = -float(grid.best_score_)
        cv_best_rmse = float(np.sqrt(cv_best_mse))

        # ===== Predict test =====
        y_pred = best_model.predict(X_test)

        # ===== Metrics regression =====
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

        # ===== Artifacts (CM png, metric json, estimator html) =====
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Confusion Matrix
            y_test_cls = pd.Series(y_test).apply(grade_to_class)
            y_pred_cls = pd.Series(y_pred).apply(grade_to_class)

            cm_path = os.path.join(tmpdir, "training_confusion_matrix.png")
            save_confusion_matrix_png(
                y_true_cls=y_test_cls,
                y_pred_cls=y_pred_cls,
                out_path=cm_path,
                title="Confusion Matrix (G3 classes: Low/Medium/High)"
            )
            mlflow.log_artifact(cm_path)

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
                "notes": "Confusion matrix dibuat dari discretize G3 -> (Low<10, Medium 10-14, High>=15) hanya untuk visualisasi."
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
