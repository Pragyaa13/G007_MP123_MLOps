
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


# Numerical input features
NUMERIC_FEATURES = [
    "queue_wait_sec",
    "agent_exp_months",
    "previous_calls",
    "issue_count",
    "hour",
    "caller_age"
]


# Categorical input features
CATEGORICAL_FEATURES = [
    "language",
    "team"
]


# All model input features
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor():

    # Numerical preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor


if __name__ == "__main__":

    preprocessor = build_preprocessor()

    print("Numerical features:", NUMERIC_FEATURES)
    print("Categorical features:", CATEGORICAL_FEATURES)
    print("Total input features:", len(FEATURES))

    print("\nPreprocessing pipeline:")
    print(preprocessor)

    print("\nPREPROCESSOR CREATED SUCCESSFULLY")
