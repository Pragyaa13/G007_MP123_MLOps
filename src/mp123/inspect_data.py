
import pandas as pd
import yaml

# Load project configuration
with open("params.yaml", "r") as file:
    config = yaml.safe_load(file)

# Load the original datasets
train = pd.read_csv(config["data"]["train_path"])
later = pd.read_csv(config["data"]["later_path"])
holdout = pd.read_csv(config["data"]["holdout_path"])

print("\n===== DATASET SHAPES =====")
print("Training:", train.shape)
print("Later:", later.shape)
print("Holdout:", holdout.shape)

print("\n===== COLUMN NAMES =====")
print(train.columns.tolist())

print("\n===== FIRST FIVE ROWS =====")
print(train.head().to_string())

print("\n===== DATA TYPES =====")
print(train.dtypes)

print("\n===== MISSING VALUES =====")
print(train.isnull().sum())

print("\n===== NUMERICAL STATISTICS =====")
print(train.describe().to_string())

print("\n===== DATA LEAKAGE INVESTIGATION =====")

missing_in_holdout = set(train.columns) - set(holdout.columns)

print("Columns absent from holdout:")
print(missing_in_holdout)

print("\nCorrelation with target:")
print(
    train.select_dtypes(include="number")
    .corr()["handle_min"]
    .sort_values(ascending=False)
)
print("\n===== DUPLICATE ROW INVESTIGATION =====")

print("Extra duplicate rows:", train.duplicated().sum())

print("\nRepeated records:")
print(train[train.duplicated(keep=False)].to_string())
print("\n===== UNIT MIXUP INVESTIGATION =====")

numeric_columns = [
    "queue_wait_sec",
    "agent_exp_months",
    "previous_calls",
    "issue_count",
    "hour",
    "caller_age"
]

for column in numeric_columns:
    print(f"\nColumn: {column}")

    print(
        train.groupby("team")[column]
        .agg(["count", "min", "mean", "median", "max"])
        .round(3)
    )
    print("\n===== SENTINEL VALUE INVESTIGATION =====")

for column in numeric_columns:
    print(f"\nColumn: {column}")

    print("Minimum:", train[column].min())
    print("Maximum:", train[column].max())

    print("Most frequent values:")
    print(train[column].value_counts().head(10))

    print("Negative values:")
    print(train.loc[train[column] < 0, column].value_counts())
    print("\n===== SPELLING VARIANTS INVESTIGATION =====")

for column in ["language", "team"]:
    print(f"\nTraining data: {column}")
    print(train[column].value_counts().to_string())

    print(f"\nLater data: {column}")
    print(later[column].value_counts().to_string())