"""
Data Preprocessing Pipeline for Real Estate Price Prediction
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles all data loading, cleaning, and feature engineering."""

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []

    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(df)} records with columns: {df.columns.tolist()}")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data...")
        df = df.drop_duplicates()
        df = df.dropna()
        # Remove negative or zero values
        df = df[(df["Area"] > 0) & (df["Price"] > 0)]
        logger.info(f"After cleaning: {len(df)} records")
        return df

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Engineering features...")
        df = df.copy()
        # Derived features
        df["price_per_sqft"] = df["Price"] / df["Area"]
        df["bed_bath_ratio"] = df["Bedrooms"] / (df["Bathrooms"] + 1)
        df["age_group"] = pd.cut(df["Age"], bins=[-1, 5, 15, 30, 50],
                                 labels=["New", "Recent", "Mid", "Old"])
        df["total_rooms"] = df["Bedrooms"] + df["Bathrooms"]
        df["is_large"] = (df["Area"] > df["Area"].median()).astype(int)
        logger.info(f"Features after engineering: {df.columns.tolist()}")
        return df

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        cat_cols = ["Location", "Property_Type", "age_group"]
        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)
                if fit:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col])
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders.get(col)
                    if le:
                        df[col] = le.transform(df[col])
        return df

    def get_features_and_target(self, df: pd.DataFrame):
        drop_cols = ["Property_ID", "Price", "price_per_sqft"]
        feature_cols = [c for c in df.columns if c not in drop_cols]
        self.feature_columns = feature_cols
        X = df[feature_cols]
        y = df["Price"]
        return X, y

    def run_pipeline(self):
        df = self.load_data()
        df = self.clean_data(df)
        df = self.feature_engineering(df)
        df = self.encode_categoricals(df, fit=True)
        X, y = self.get_features_and_target(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test, self


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    preprocessor = DataPreprocessor(os.path.join(base, "house_prices.csv"))
    X_train, X_test, y_train, y_test, _ = preprocessor.run_pipeline()
    print("Preprocessing complete.")
    print(f"X_train shape: {X_train.shape}")
    print(f"Feature columns: {X_train.columns.tolist()}")
