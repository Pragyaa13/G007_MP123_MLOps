import pandas as pd
import joblib
import yaml
import mlflow

from pathlib import Path
from preprocessing import FEATURES

with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

mlflow.set_tracking_uri(
    config["mlflow"]["tracking_uri"]
)

client = mlflow.MlflowClient()

champion = client.get_model_version_by_alias(
    config["mlflow"]["registered_model_name"],
    "champion"
)

print("Champion version:", champion.version)

model = joblib.load(config["output"]["model_path"])

holdout = pd.read_csv(
    config["data"]["holdout_path"]
)

output_path = Path(config["output"]["predictions_path"])
output_path.parent.mkdir(parents=True, exist_ok=True)

# Example: predict and export a dataset
predictions = model.predict(holdout[FEATURES])

result = pd.DataFrame({
    "record_id": holdout["record_id"],
    "prediction": predictions
})

result.to_csv(output_path, index=False)

print("\n===== HOLDOUT PREDICTIONS SAVED =====")
print("Output file:", output_path)
print("Shape:", result.shape)
print("Missing values:", result.isna().sum().sum())
print(result.head())