"""Automated preprocessing for the Telco Customer Churn dataset.

Converts the manual steps from Eksperimen_Albert-Ade-Kristadeo.ipynb into a
reusable, callable pipeline so it can run standalone or inside CI.
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BINARY_MAP_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
GENDER_MAP = {"Female": 0, "Male": 1}
YES_NO_MAP = {"Yes": 1, "No": 0}
ONE_HOT_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COLUMN = "Churn"


def preprocess_data(input_path: str, output_dir: str, test_size: float = 0.2, random_state: int = 42):
    """Load the raw Telco Customer Churn CSV and return (train_df, test_df) ready for training.

    Also writes train.csv/test.csv to output_dir.
    """
    df = pd.read_csv(input_path)

    df = df.drop(columns=["customerID"])

    # TotalCharges is stored as string and has 11 blank rows (all tenure == 0,
    # i.e. brand-new customers who haven't been billed yet) -> impute as 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df["gender"] = df["gender"].map(GENDER_MAP)
    for col in BINARY_MAP_COLUMNS:
        df[col] = df[col].map(YES_NO_MAP)

    df = pd.get_dummies(df, columns=ONE_HOT_COLUMNS, drop_first=True)

    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train[NUMERIC_COLUMNS] = scaler.fit_transform(X_train[NUMERIC_COLUMNS])
    X_test[NUMERIC_COLUMNS] = scaler.transform(X_test[NUMERIC_COLUMNS])

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    return train_df, test_df


def main():
    parser = argparse.ArgumentParser(description="Preprocess the Telco Customer Churn dataset")
    parser.add_argument(
        "--input",
        default=os.path.join("..", "telco_customer_churn_raw", "Telco-Customer-Churn.csv"),
        help="Path to the raw Telco-Customer-Churn.csv file",
    )
    parser.add_argument(
        "--output",
        default="telco_customer_churn_preprocessing",
        help="Directory to write train.csv/test.csv into",
    )
    args = parser.parse_args()

    train_df, test_df = preprocess_data(args.input, args.output)
    print(f"Saved train.csv ({train_df.shape}) and test.csv ({test_df.shape}) to {args.output}")


if __name__ == "__main__":
    main()
