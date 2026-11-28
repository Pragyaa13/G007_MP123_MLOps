import numpy as np
import pandas as pd
import yaml
import joblib
import mlflow

from sklearn.metrics import mean_absolute_error

from clean_data import clean_data
from preprocessing import FEATURES, NUMERIC_FEATURES


# Load configuration
with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


# Load datasets
raw_train = pd.read_csv(config["data"]["train_path"])

raw_later = pd.read_csv(config["data"]["later_path"])


# Clean datasets
train = clean_data(raw_train, is_training=True)

later = clean_data(raw_later, is_training=False)


# Load version 1 model
model_v1 = joblib.load("models/model_v1.joblib")


print("\n===== MONITORING DATA VERIFICATION =====")
print("Training data shape:", train.shape)
print("Later data shape:", later.shape)
print("Numerical features:", NUMERIC_FEATURES)
print("Version 1 model loaded successfully")

def calculate_psi(expected, actual, bins=10):
    expected = expected.dropna().to_numpy()
    actual = actual.dropna().to_numpy()

    # Create reference bin boundaries
    boundaries = np.quantile(
        expected,
        np.linspace(0, 1, bins + 1)
    )

    boundaries = np.unique(boundaries)

    boundaries[0] = -np.inf
    boundaries[-1] = np.inf

    # Count observations in each bin
    expected_counts = np.histogram(
        expected, bins=boundaries
    )[0]

    actual_counts = np.histogram(
        actual, bins=boundaries
    )[0]

    # Convert counts into proportions
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Prevent division by zero
    expected_pct = np.maximum(expected_pct, 0.0001)
    actual_pct = np.maximum(actual_pct, 0.0001)

    # Calculate PSI
    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)

psi_results = {}

print("\n===== FEATURE DRIFT ANALYSIS =====")

for feature in NUMERIC_FEATURES:

    psi_value = calculate_psi(
        train[feature],
        later[feature],
        bins=config["monitoring"]["psi_bins"]
    )

    psi_results[feature] = psi_value

    print(f"{feature}: PSI = {psi_value:.6f}")


most_drifted_feature = max(
    psi_results,
    key=psi_results.get
)

print("\nMost drifted feature:", most_drifted_feature)

# Evaluate version 1 on later data
target = config["model"]["target"]

later_predictions = model_v1.predict(
    later[FEATURES]
)

evaluation = later.copy()

evaluation["prediction"] = later_predictions

mae_by_group = {}

print("\n===== MAE BY TEAM =====")

for team, group in evaluation.groupby("team"):

    group_mae = mean_absolute_error(
        group[target],
        group["prediction"]
    )

    mae_by_group[team] = float(group_mae)

    print(f"{team}: MAE = {group_mae:.6f}")


worst_served_group = max(
    mae_by_group,
    key=mae_by_group.get
)

print("\nWorst served group:", worst_served_group)

overall_mae = mean_absolute_error(
    later[target],
    later_predictions
)

print("Overall later MAE:", round(overall_mae, 6))

# Prepare retraining data

later["date"] = pd.to_datetime(later["date"])

later_sorted = later.sort_values("date").reset_index(drop=True)

split_index = int(
    len(later_sorted) * config["monitoring"]["retrain_fraction"]
)

later_retrain = later_sorted.iloc[:split_index]

check_data = later_sorted.iloc[split_index:]

retrain_data = pd.concat(
    [train, later_retrain],
    ignore_index=True
)

print("\n===== RETRAINING DATA =====")
print("Later retraining rows:", len(later_retrain))
print("Combined training rows:", len(retrain_data))
print("Evaluation rows:", len(check_data))

from sklearn.base import clone



# Retrain version 2
model_v2 = clone(model_v1)

model_v2.fit(
    retrain_data[FEATURES],
    retrain_data[target]
)

# Evaluate both models on the same 90 records
mae_v1_on_check = mean_absolute_error(
    check_data[target],
    model_v1.predict(check_data[FEATURES])
)

mae_v2_on_check = mean_absolute_error(
    check_data[target],
    model_v2.predict(check_data[FEATURES])
)

# Compare model performance
print("\n===== MODEL COMPARISON =====")

print("Version 1 MAE:", round(mae_v1_on_check, 6))
print("Version 2 MAE:", round(mae_v2_on_check, 6))

improvement = (
    (mae_v1_on_check - mae_v2_on_check)
    / mae_v1_on_check
) * 100

print(f"MAE improvement: {improvement:.2f}%")

print(
    "Required improvement:",
    config["monitoring"]["improvement_threshold"] * 100,
    "%"
)

# Save retrained model separately
joblib.dump(model_v2, "models/model_v2.joblib")

print("\n===== MODEL SAVED =====")
print("Version 2 saved to models/model_v2.joblib")