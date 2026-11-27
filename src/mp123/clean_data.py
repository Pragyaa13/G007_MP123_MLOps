
import pandas as pd
import numpy as np
import yaml

from pathlib import Path


# Load project configuration
with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


def clean_data(df, is_training=False):
    # Protect the original dataset
    df = df.copy()

    # 1. Remove the leaking column
    df = df.drop(
        columns=["duration_from_phone_bill"],
        errors="ignore"
    )

    # 2. Apply corrections specific to the original training data
    if is_training:

        # Correct Team Alpha's queue waiting time
        alpha_mask = df["team"].eq("Team Alpha")

        df.loc[alpha_mask, "queue_wait_sec"] = (
            df.loc[alpha_mask, "queue_wait_sec"] * 60
        )

        # Identify the stuck sensor period
        dates = pd.to_datetime(df["date"])

        stuck_mask = dates.between(
            "2026-04-02",
            "2026-04-15"
        )

        # Replace corrupted hour values with missing values
        df.loc[stuck_mask, "hour"] = np.nan

    # 3. Replace sentinel values
    df["previous_calls"] = df["previous_calls"].replace(
        -999, np.nan
    )

    # 4. Normalize language categories
    df["language"] = (
        df["language"]
        .str.strip()
        .str.lower()
        .replace({
            "eng.": "english",
            "hin.": "hindi",
            "reg.": "regional"
        })
    )

    # Return the cleaned dataset
    return df


# Verify the cleaning function
if __name__ == "__main__":

    train = pd.read_csv(config["data"]["train_path"])

    cleaned = clean_data(train, is_training=True)

    print("\n===== DATA CLEANING VERIFICATION =====")

    print("\nOriginal shape:", train.shape)
    print("Cleaned shape:", cleaned.shape)

    print("\n===== MISSING VALUES =====")
    print(cleaned.isna().sum())

    print("\n===== LANGUAGE CATEGORIES =====")
    print(cleaned["language"].value_counts())

    print("\n===== QUEUE WAITING TIME BY TEAM =====")
    print(
        cleaned.groupby("team")["queue_wait_sec"]
        .mean()
        .round(3)
    )

    print("\n===== LEAKAGE VERIFICATION =====")
    print(
        "Leaking column present:",
        "duration_from_phone_bill" in cleaned.columns
    )

    print("\n===== DUPLICATE VERIFICATION =====")
    print("Duplicate rows:", cleaned.duplicated().sum())

    print("\n===== DATA CLEANING COMPLETE =====")
