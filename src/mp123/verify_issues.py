import pandas as pd

train = pd.read_csv("data/raw/train.csv")
later = pd.read_csv("data/raw/later.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)


# 1. Verify unit mixup

print("\n===== UNIT MIXUP VERIFICATION =====")

print("\nTraining data:")
print(
    train.groupby("team")["queue_wait_sec"]
    .agg(["count", "min", "mean", "median", "max"])
    .round(3)
)

print("\nLater data:")
print(
    later.groupby("team")["queue_wait_sec"]
    .agg(["count", "min", "mean", "median", "max"])
    .round(3)
)

alpha = train.loc[
    train["team"] == "Team Alpha",
    "queue_wait_sec"
]

print("\nTeam Alpha after multiplying by 60:")
print((alpha * 60).describe().round(3))


# 2. Verify sentinel values

print("\n===== SENTINEL VERIFICATION =====")

print("Sentinel count:",
      (train["previous_calls"] == -999).sum())

valid_calls = train.loc[
    train["previous_calls"] != -999,
    "previous_calls"
]

print("Valid previous_calls median:",
      valid_calls.median())


# 3. Verify spelling variants

print("\n===== LANGUAGE VERIFICATION =====")

for value, count in train["language"].value_counts().items():
    print(repr(value), ":", count)

normalized = (
    train["language"]
    .str.strip()
    .str.lower()
    .replace({
        "eng.": "english",
        "hin.": "hindi",
        "reg.": "regional"
    })
)

print("\nNormalized language counts:")
print(normalized.value_counts())

print("\nAffected rows:",
      (train["language"] != normalized).sum())


# 4. Investigate stuck sensor

print("\n===== STUCK SENSOR INVESTIGATION =====")

print("\nHour distribution in training data:")
print(train["hour"].value_counts().sort_index())

print("\nHour distribution in later data:")
print(later["hour"].value_counts().sort_index())

print("\nHour distribution by team:")
print(pd.crosstab(train["hour"], train["team"]))

print("\nHour 14 frequency by date:")

daily = train.assign(
    hour_14=train["hour"].eq(14)
).groupby("date").agg(
    total_rows=("hour", "size"),
    hour_14_rows=("hour_14", "sum")
)

daily["percentage"] = (
    daily["hour_14_rows"] / daily["total_rows"] * 100
).round(2)

print(
    daily.sort_values(
        "percentage", ascending=False
    ).head(25)
)

print("\nHour 14 frequency by date and team:")

daily_team = train.assign(
    hour_14=train["hour"].eq(14)
).groupby(["date", "team"]).agg(
    total_rows=("hour", "size"),
    hour_14_rows=("hour_14", "sum")
)

print(
    daily_team.sort_values(
        "hour_14_rows", ascending=False
    ).head(20)
)


# 5. Investigate target typos

print("\n===== TARGET TYPO INVESTIGATION =====")

print("\nTraining target statistics:")
print(train["handle_min"].describe())

print("\nLater target statistics:")
print(later["handle_min"].describe())

print("\nNon-positive target values:")
print((train["handle_min"] <= 0).sum())

print("\nSmallest target values:")
print(train["handle_min"].nsmallest(10))

print("\nLargest target values:")
print(train["handle_min"].nlargest(10))

difference = (
    train["handle_min"]
    - train["duration_from_phone_bill"]
).abs()

print("\nLargest differences from phone bill duration:")
print(difference.nlargest(15))

print("\nTarget difference statistics:")
print(difference.describe())


# 6. Verify duplicate records

print("\n===== DUPLICATE VERIFICATION =====")

print("Exact duplicate rows:",
      train.duplicated().sum())

print("Duplicate record IDs:",
      train["record_id"].duplicated().sum())

print("Duplicate rows excluding record ID:",
      train.drop(columns=["record_id"]).duplicated().sum())

print("\n===== INVESTIGATION COMPLETE =====")