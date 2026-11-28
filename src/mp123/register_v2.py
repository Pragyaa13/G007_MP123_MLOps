import hashlib
import joblib
import yaml
import mlflow
import mlflow.sklearn

from pathlib import Path

with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

mlflow.set_tracking_uri(
    config["mlflow"]["tracking_uri"]
)

mlflow.set_experiment(
    config["mlflow"]["experiment_name"]
)

model_v2 = joblib.load("models/model_v2.joblib")

data_sha256 = hashlib.sha256(
    Path(config["data"]["train_path"]).read_bytes()
).hexdigest()

client = mlflow.MlflowClient()

model_name = config["mlflow"]["registered_model_name"]

versions = client.search_model_versions(
    f"name='{model_name}'"
)

if any(int(v.version) >= 2 for v in versions):
    raise RuntimeError("Version 2 already exists.")

print("Model loaded successfully")
print("Training data SHA256:", data_sha256)
print("Registry ready for version 2")

with mlflow.start_run(run_name="Version_2_Retraining"):

    mlflow.log_param("data_sha256", data_sha256)
    mlflow.log_param("model_name", "LinearRegression")
    mlflow.log_param("training_rows", 1210)
    mlflow.log_param("evaluation_rows", 90)

    mlflow.log_metric("check_mae", 1.724757)
    mlflow.log_metric("mae_v1_on_check", 1.903430)

    model_info = mlflow.sklearn.log_model(
        sk_model=model_v2,
        name="model",
        serialization_format="cloudpickle"
    )

    registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=model_name
)

print("\n===== VERSION 2 REGISTERED =====")
print("Registered model:", registered_model.name)
print("Model version:", registered_model.version)