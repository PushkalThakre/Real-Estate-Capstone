"""
Model Evaluation — Real Estate Price Prediction
Generates detailed evaluation reports, residual plots, and feature importance charts.
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend

from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from preprocess import DataPreprocessor


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def plot_predictions(y_true, y_pred, model_name: str, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Model Evaluation — {model_name}", fontsize=14, fontweight="bold")

    # Actual vs Predicted
    axes[0].scatter(y_true / 1e6, y_pred / 1e6, alpha=0.5, color="steelblue", edgecolors="none")
    mn = min(y_true.min(), y_pred.min()) / 1e6
    mx = max(y_true.max(), y_pred.max()) / 1e6
    axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=1.5)
    axes[0].set_xlabel("Actual Price (₹ M)")
    axes[0].set_ylabel("Predicted Price (₹ M)")
    axes[0].set_title("Actual vs Predicted")
    axes[0].grid(True, alpha=0.3)

    # Residuals
    residuals = (y_pred - y_true) / 1e6
    axes[1].hist(residuals, bins=30, color="coral", edgecolor="black", alpha=0.7)
    axes[1].axvline(0, color="black", linewidth=1.5, linestyle="--")
    axes[1].set_xlabel("Residual (₹ M)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residuals Distribution")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {save_path}")


def plot_feature_importance(model, feature_names: list, save_path: str):
    if not hasattr(model, "feature_importances_"):
        print("Model does not support feature_importances_. Skipping plot.")
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_n = min(10, len(feature_names))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        range(top_n),
        importances[indices[:top_n]][::-1],
        color="steelblue",
        edgecolor="black",
        alpha=0.8,
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices[:top_n]][::-1])
    ax.set_xlabel("Importance Score")
    ax.set_title("Top Feature Importances")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Feature importance plot saved: {save_path}")


def generate_report(metrics: dict, model_name: str, output_path: str):
    report = f"""
====================================================
  REAL ESTATE PRICE PREDICTION — EVALUATION REPORT
====================================================
  Model      : {model_name}
  Dataset    : house_prices.csv (300 records)
  Target     : Price (INR)
----------------------------------------------------
  PERFORMANCE METRICS
  R² Score   : {metrics['r2']:.4f}
  MAE        : ₹{metrics['mae']:,.0f}
  RMSE       : ₹{metrics['rmse']:,.0f}
  MAPE       : {metrics['mape']:.2f}%
----------------------------------------------------
  INTERPRETATION
  • R² = {metrics['r2']:.4f} → Model explains {metrics['r2']*100:.1f}% of price variance
  • Mean absolute error of ₹{metrics['mae']/1e6:.2f}M per prediction
  • Predictions are within ±{metrics['mape']:.1f}% of actual price on average
====================================================
"""
    with open(output_path, "w") as f:
        f.write(report)
    print(report)


def run_evaluation():
    base = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base, "..", "..", "backend", "models", "production_model.pkl")
    data_path = os.path.join(base, "..", "data", "house_prices.csv")
    out_dir = os.path.join(base, "..", "..", "docs", "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}. Run train.py first.")
        return

    bundle = load_model(model_path)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    model_name = bundle["name"]

    # Reconstruct test set
    df = preprocessor.load_data()
    df = preprocessor.clean_data(df)
    df = preprocessor.feature_engineering(df)
    df = preprocessor.encode_categoricals(df, fit=False)
    X, y = preprocessor.get_features_and_target(df)

    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    y_pred = model.predict(X_test)
    from sklearn.metrics import mean_squared_error
    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
        "mape": np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
    }

    generate_report(metrics, model_name, os.path.join(out_dir, "evaluation_report.txt"))
    plot_predictions(y_test.values, y_pred, model_name, os.path.join(out_dir, "predictions.png"))
    plot_feature_importance(model, list(X_test.columns), os.path.join(out_dir, "feature_importance.png"))


if __name__ == "__main__":
    run_evaluation()
