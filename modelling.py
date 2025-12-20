import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def main():
    # MLflow setup
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Student Performance Prediction")

    # Load data
    df = pd.read_csv("namadataset_prepocessing/student_performance_processed.csv")

    target_column = "G3"
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # autolog
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RF_Autolog"):
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        model.fit(X_train, y_train)


if __name__ == "__main__":
    main()
