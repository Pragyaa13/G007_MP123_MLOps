import hashlib
import pandas as pd
import yaml
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from clean_data import clean_data   
from preprocessing import build_preprocessor, FEATURES

# Load project configuration
with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


# Load original training data
train_path = Path(config["data"]["train_path"])

raw_data = pd.read_csv(train_path)


# Calculate SHA-256 hash of original training data
data_sha256 = hashlib.sha256(
    train_path.read_bytes()
).hexdigest()


# Clean the training dataset
cleaned_data = clean_data(raw_data, is_training=True)


# Separate input features and target
X = cleaned_data[FEATURES]
y = cleaned_data[config["model"]["target"]]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=config["model"]["test_size"],
    random_state=config["model"]["random_state"]
)


print("\n===== TRAINING DATA VERIFICATION =====")
print("Data SHA-256:", data_sha256)
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Training target:", y_train.shape)
print("Validation target:", y_val.shape)

# Configure MLflow
mlflow.set_tracking_uri(
    config["mlflow"]["tracking_uri"]
)

mlflow.set_experiment(
    config["mlflow"]["experiment_name"]
)

print("\nMLflow configured successfully")

# Define candidate regression models
models = {
    "LinearRegression": LinearRegression(),

    "RandomForest": RandomForestRegressor(
        n_estimators=100,
        random_state=config["model"]["random_state"]
    ),

    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=config["model"]["random_state"]
    )
}

print("\nCandidate models:", list(models.keys()))
# Initialize model comparison
best_mae = float("inf")
best_model = None
best_model_name = None
best_run_id = None

results = []

print("\n===== MODEL TRAINING STARTED =====")
for model_name, estimator in models.items():

    with mlflow.start_run(run_name=model_name):

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)

        print(f"{model_name}: MAE = {mae:.4f}")
        mlflow.log_param("model_name", model_name)

        mlflow.log_param("data_sha256", data_sha256)

        mlflow.log_param(
            "random_state",
            config["model"]["random_state"]
        )

        mlflow.log_metric("val_mae", mae)
        mlflow.log_metric("val_mae", mae)
        results.append({
            "model": model_name,
            "mae": mae
        })

        if mae < best_mae:
            best_mae = mae
            best_model = pipeline
            best_model_name = model_name
            best_run_id = mlflow.active_run().info.run_id    
print("\n===== MODEL COMPARISON =====")
print(pd.DataFrame(results).sort_values("mae"))

print("\n===== BEST MODEL =====")
print("Model:", best_model_name)
print("Validation MAE:", round(best_mae, 4))
print("Best run ID:", best_run_id)               
# Save the best fitted model pipeline
model_path = Path(config["output"]["model_path"])

model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, model_path)

print("\n===== MODEL SAVED SUCCESSFULLY =====")
print("Model saved at:", model_path)
# Log the winning model to its MLflow run
with mlflow.start_run(run_id=best_run_id):

    model_info = mlflow.sklearn.log_model(
        sk_model=best_model,
        name="model",
        serialization_format="cloudpickle"
    )

print("\nModel logged to MLflow")
print("Model URI:", model_info.model_uri)
# Register the best model
registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=config["mlflow"]["registered_model_name"]
)

print("\n===== MODEL REGISTERED =====")
print("Registered model:", registered_model.name)
print("Model version:", registered_model.version)
# Assign champion alias
client = mlflow.MlflowClient()

client.set_registered_model_alias(
    registered_model.name,
    "champion",
    registered_model.version
)

print("\n===== CHAMPION ALIAS ASSIGNED =====")
print("Champion model:", registered_model.name)
print("Champion version:", registered_model.version)