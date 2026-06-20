"""Data loading, cleaning and preprocessing for the Telco Customer Churn dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"

# Columns that are numeric in the raw file (TotalCharges arrives as a string).
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco churn CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe.

    - Drops the customerID identifier (no predictive value).
    - Converts TotalCharges to numeric; blank strings become NaN.
    - Fills missing TotalCharges with 0 (these are brand-new customers
      with tenure == 0 who have not been billed yet).
    - Normalises 'No internet service' / 'No phone service' to 'No'.
    """
    df = df.copy()
    df = df.drop(columns=["customerID"])

    # TotalCharges contains blank strings for customers with tenure 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Collapse redundant categories so encodings stay compact.
    df = df.replace({"No internet service": "No", "No phone service": "No"})

    # Binary target: 1 = churned, 0 = retained.
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical variables (drop_first avoids collinearity)."""
    categorical_cols = df.drop(columns=["Churn"]).select_dtypes(include="object").columns
    return pd.get_dummies(df, columns=list(categorical_cols), drop_first=True)


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split with standard-scaled numeric columns.

    Returns X_train, X_test, y_train, y_test, scaler.
    """
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit the scaler on training data only to avoid data leakage.
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])
    return X_train, X_test, y_train, y_test, scaler


def get_processed_data():
    """Convenience helper running the full preprocessing pipeline."""
    df = clean_data(load_raw_data())
    return split_and_scale(encode_features(df))
