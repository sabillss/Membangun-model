import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import numpy as np

# Set MLflow Tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# Create a new MLflow Experiment
mlflow.set_experiment("Student Performance Prediction")

# Load preprocessed dataset
df = pd.read_csv('namadataset_prepocessing/student_performance_processed.csv')

# Target adalah G3
target_column = 'G3'

# Split features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define hyperparameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

# MANUAL LOGGING
with mlflow.start_run(run_name="RandomForest_Tuned"):
    
    # Hyperparameter tuning
    rf = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='neg_mean_squared_error', 
        n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    
    # Predict
    y_pred = best_model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # ===== MANUAL LOGGING - Parameters =====
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_param("cv_folds", 5)
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("target_column", target_column)
    
    # ===== MANUAL LOGGING - Metrics =====
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2_score", r2)
    mlflow.log_metric("training_score", -grid_search.best_score_)  # negative karena scoring
    
    # ===== 1. PREDICTION PLOT (training_confusion_matrix.png) =====
    # Untuk regresi, buat scatter plot actual vs predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual G3')
    plt.ylabel('Predicted G3')
    plt.title('Actual vs Predicted Student Grades')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('training_confusion_matrix.png', dpi=150, bbox_inches='tight')
    mlflow.log_artifact('training_confusion_matrix.png')
    plt.close()
    
    # ===== 2. METRIC INFO JSON =====
    metric_info = {
        "metrics": {
            "rmse": float(rmse),
            "mae": float(mae),
            "r2_score": float(r2),
            "training_rmse": float(np.sqrt(-grid_search.best_score_))
        },
        "best_params": grid_search.best_params_,
        "cv_results": {
            "mean_test_score": float(-grid_search.cv_results_['mean_test_score'].max()),
            "std_test_score": float(grid_search.cv_results_['std_test_score'][grid_search.best_index_])
        },
        "target_column": target_column
    }
    
    with open('metric_info.json', 'w') as f:
        json.dump(metric_info, f, indent=4)
    
    mlflow.log_artifact('metric_info.json')
    
    # ===== 3. ESTIMATOR HTML =====
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Model Estimator Report - Student Grade Prediction</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #333; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #4CAF50; color: white; }}
            .metric {{ font-weight: bold; color: #2196F3; }}
        </style>
    </head>
    <body>
        <h1>Random Forest Regressor - Student Grade Prediction</h1>
        <p><strong>Target Column:</strong> {target_column} (Final Grade)</p>
        
        <h2>Best Hyperparameters</h2>
        <table>
            <tr><th>Parameter</th><th>Value</th></tr>
    """
    
    for param, value in grid_search.best_params_.items():
        html_content += f"<tr><td>{param}</td><td>{value}</td></tr>\n"
    
    html_content += f"""
        </table>
        
        <h2>Model Performance Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td class="metric">RMSE (Root Mean Squared Error)</td><td>{rmse:.4f}</td></tr>
            <tr><td class="metric">MAE (Mean Absolute Error)</td><td>{mae:.4f}</td></tr>
            <tr><td class="metric">R² Score</td><td>{r2:.4f}</td></tr>
            <tr><td class="metric">CV Best RMSE</td><td>{np.sqrt(-grid_search.best_score_):.4f}</td></tr>
        </table>
        
        <h2>Feature Importances (Top 10)</h2>
        <table>
            <tr><th>Feature</th><th>Importance</th></tr>
    """
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    for _, row in feature_importance.iterrows():
        html_content += f"<tr><td>{row['feature']}</td><td>{row['importance']:.4f}</td></tr>\n"
    
    html_content += """
        </table>
    </body>
    </html>
    """
    
    with open('estimator.html', 'w') as f:
        f.write(html_content)
    
    mlflow.log_artifact('estimator.html')
    
    # ===== MANUAL LOGGING - Model =====
    mlflow.sklearn.log_model(
        best_model, 
        "model",
        signature=mlflow.models.infer_signature(X_train, best_model.predict(X_train))
    )