"""
Model Training Pipeline — Real Estate Price Prediction
Trains XGBoost, Random Forest, and Ridge regression,
logs experiments with MLflow, saves the best model.
"""
import os
import pickle
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from preprocess import DataPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trains, evaluates, and persists ML models."""

    MODELS = {
        "Ridge": Ridge(alpha=10.0),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=5, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
    }

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.results = {}

        if XGBOOST_AVAILABLE:
            self.MODELS["XGBoost"] = XGBRegressor(
                n_estimators=200,
                learning_rate=0.08,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="rmse",
            )

        if MLFLOW_AVAILABLE:
            mlflow.set_experiment("real_estate_pricing")

    def evaluate(self, model, X_train, y_train, X_test, y_test) -> dict:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        train_preds = model.predict(X_train)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        train_r2 = r2_score(y_train, train_preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1
        )
        return {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "train_r2": round(train_r2, 4),
            "mape": round(mape, 2),
            "cv_r2_mean": round(cv_scores.mean(), 4),
            "cv_r2_std": round(cv_scores.std(), 4),
        }

    def train_all(self, X_train, y_train, X_test, y_test):
        logger.info("Training all models...")
        best_model = None
        best_r2 = -np.inf

        for name, model in self.MODELS.items():
            logger.info(f"  Training {name}...")
            if MLFLOW_AVAILABLE:
                with mlflow.start_run(run_name=name):
                    metrics = self.evaluate(model, X_train, y_train, X_test, y_test)
                    mlflow.log_metrics(metrics)
                    mlflow.sklearn.log_model(model, name)
            else:
                metrics = self.evaluate(model, X_train, y_train, X_test, y_test)

            self.results[name] = metrics
            logger.info(f"    {name}: R²={metrics['r2']:.4f}, MAE=₹{metrics['mae']:,.0f}, MAPE={metrics['mape']:.1f}%")

            if metrics["r2"] > best_r2:
                best_r2 = metrics["r2"]
                best_model = (name, model)

        logger.info(f"\nBest model: {best_model[0]} (R²={best_r2:.4f})")
        return best_model

    def save_model(self, model, name: str, preprocessor):
        path = os.path.join(self.model_dir, "production_model.pkl")
        bundle = {"model": model, "preprocessor": preprocessor, "name": name}
        with open(path, "wb") as f:
            pickle.dump(bundle, f)
        logger.info(f"Model saved to {path}")
        return path

    def print_results(self):
        print("\n" + "=" * 70)
        print("MODEL COMPARISON RESULTS")
        print("=" * 70)
        print(f"{'Model':<22} {'R²':>8} {'MAE (₹)':>14} {'MAPE':>8} {'CV R²':>8}")
        print("-" * 70)
        for name, m in self.results.items():
            print(f"{name:<22} {m['r2']:>8.4f} {m['mae']:>14,.0f} {m['mape']:>7.1f}% {m['cv_r2_mean']:>8.4f}")
        print("=" * 70)


def run_training():
    base = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base, "..", "data", "house_prices.csv")
    model_dir = os.path.join(base, "..", "..", "backend", "models")

    preprocessor = DataPreprocessor(data_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocessor.run_pipeline()

    trainer = ModelTrainer(model_dir=model_dir)
    best_name, best_model = trainer.train_all(X_train, y_train, X_test, y_test)
    trainer.save_model(best_model, best_name, preprocessor)
    trainer.print_results()

    print(f"\n✅ Best Model: {best_name}")
    print(f"   R² Score  : {trainer.results[best_name]['r2']:.4f}")
    print(f"   MAE       : ₹{trainer.results[best_name]['mae']:,.0f}")
    print(f"   MAPE      : {trainer.results[best_name]['mape']:.1f}%")


if __name__ == "__main__":
    run_training()
