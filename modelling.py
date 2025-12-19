import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor  # REGRESSOR untuk prediksi nilai
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Set MLflow Tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# Create a new MLflow Experiment
mlflow.set_experiment("Student Performance Prediction")

# Load preprocessed dataset
df = pd.read_csv('namadataset_prepocessing/student_performance_processed.csv')

# Target adalah G3 (Grade 3 - Final Grade)
target_column = 'G3'

# Split features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Enable autologging
mlflow.sklearn.autolog()

# Start MLflow run
with mlflow.start_run(run_name="RandomForest_Basic"):
    # Train model (REGRESSOR karena prediksi nilai numerik)
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)