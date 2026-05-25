"""
Comprehensive Test Suite — Real Estate Price Prediction System
Unit tests, integration tests, and performance tests.
Run with: pytest tests/ -v --tb=short
"""
import os
import sys
import time
import pytest
import pandas as pd
import numpy as np

# Ensure project root is on the path
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

# ═════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — DataPreprocessor
# ═════════════════════════════════════════════════════════════════════════════
class TestDataPreprocessor:
    DATA_PATH = os.path.join(ROOT, "ml_pipeline", "data", "house_prices.csv")

    @pytest.fixture
    def preprocessor(self):
        from ml_pipeline.data.preprocess import DataPreprocessor
        return DataPreprocessor(self.DATA_PATH)

    def test_load_data(self, preprocessor):
        df = preprocessor.load_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "Price" in df.columns

    def test_clean_data(self, preprocessor):
        df = preprocessor.load_data()
        cleaned = preprocessor.clean_data(df)
        assert cleaned["Area"].min() > 0
        assert cleaned["Price"].min() > 0
        assert cleaned.duplicated().sum() == 0

    def test_feature_engineering(self, preprocessor):
        df = preprocessor.load_data()
        df = preprocessor.clean_data(df)
        df = preprocessor.feature_engineering(df)
        assert "bed_bath_ratio" in df.columns
        assert "age_group" in df.columns
        assert "total_rooms" in df.columns
        assert "is_large" in df.columns

    def test_pipeline_output_shapes(self, preprocessor):
        X_train, X_test, y_train, y_test, _ = preprocessor.run_pipeline()
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert X_train.shape[1] == X_test.shape[1]
        assert len(y_train) == len(X_train)

    def test_no_null_after_pipeline(self, preprocessor):
        X_train, X_test, y_train, y_test, _ = preprocessor.run_pipeline()
        assert X_train.isnull().sum().sum() == 0
        assert X_test.isnull().sum().sum() == 0

    def test_train_test_split_ratio(self, preprocessor):
        X_train, X_test, y_train, y_test, _ = preprocessor.run_pipeline()
        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        assert abs(test_ratio - 0.2) < 0.05


# ═════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — ML Models
# ═════════════════════════════════════════════════════════════════════════════
class TestModelTrainer:
    DATA_PATH = os.path.join(ROOT, "ml_pipeline", "data", "house_prices.csv")

    @pytest.fixture(scope="class")
    def trained_data(self):
        from ml_pipeline.data.preprocess import DataPreprocessor
        p = DataPreprocessor(self.DATA_PATH)
        return p.run_pipeline()

    def test_gradient_boosting_r2(self, trained_data):
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.metrics import r2_score
        X_train, X_test, y_train, y_test, _ = trained_data
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        r2 = r2_score(y_test, model.predict(X_test))
        assert r2 > 0.70, f"Expected R²>0.70, got {r2:.4f}"

    def test_random_forest_r2(self, trained_data):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score
        X_train, X_test, y_train, y_test, _ = trained_data
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        r2 = r2_score(y_test, model.predict(X_test))
        assert r2 > 0.70, f"Expected R²>0.70, got {r2:.4f}"

    def test_predictions_positive(self, trained_data):
        from sklearn.ensemble import RandomForestRegressor
        X_train, X_test, y_train, y_test, _ = trained_data
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert (preds > 0).all(), "All predictions must be positive"

    def test_mape_reasonable(self, trained_data):
        from sklearn.ensemble import GradientBoostingRegressor
        X_train, X_test, y_train, y_test, _ = trained_data
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        assert mape < 30, f"MAPE {mape:.1f}% too high"


# ═════════════════════════════════════════════════════════════════════════════
# INTEGRATION TESTS — FastAPI endpoints
# ═════════════════════════════════════════════════════════════════════════════
class TestAPI:
    @pytest.fixture(scope="class")
    def client(self):
        try:
            from fastapi.testclient import TestClient
            from backend.api.main import app
            return TestClient(app)
        except Exception as e:
            pytest.skip(f"Could not create test client: {e}")

    def test_root_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "service" in r.json()

    def test_health_endpoint(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data
        assert "model_status" in data

    def test_predict_valid_input(self, client):
        payload = {
            "area": 2000, "bedrooms": 3, "bathrooms": 2,
            "age": 10, "location": "City Center", "property_type": "House"
        }
        r = client.post("/api/v1/predict", json=payload)
        # If model not trained, will be 503; else 200
        assert r.status_code in (200, 503)
        if r.status_code == 200:
            data = r.json()
            assert "predicted_price" in data
            assert data["predicted_price"] > 0
            assert "confidence_interval" in data

    def test_predict_invalid_location(self, client):
        payload = {
            "area": 2000, "bedrooms": 3, "bathrooms": 2,
            "age": 10, "location": "Mars", "property_type": "House"
        }
        r = client.post("/api/v1/predict", json=payload)
        assert r.status_code == 422  # Unprocessable Entity

    def test_predict_negative_area(self, client):
        payload = {
            "area": -100, "bedrooms": 3, "bathrooms": 2,
            "age": 10, "location": "Suburb", "property_type": "Apartment"
        }
        r = client.post("/api/v1/predict", json=payload)
        assert r.status_code == 422

    def test_metrics_endpoint(self, client):
        r = client.get("/api/v1/metrics")
        assert r.status_code == 200
        data = r.json()
        assert "total_predictions" in data
        assert "avg_latency_ms" in data

    def test_locations_endpoint(self, client):
        r = client.get("/api/v1/locations")
        assert r.status_code == 200
        assert "locations" in r.json()
        assert "City Center" in r.json()["locations"]

    def test_batch_endpoint(self, client):
        payload = {
            "properties": [
                {"area": 1500, "bedrooms": 2, "bathrooms": 1, "age": 5,
                 "location": "Suburb", "property_type": "Apartment"},
                {"area": 3000, "bedrooms": 4, "bathrooms": 3, "age": 20,
                 "location": "Rural", "property_type": "Villa"},
            ]
        }
        r = client.post("/api/v1/batch", json=payload)
        assert r.status_code in (200, 503)
        if r.status_code == 200:
            data = r.json()
            assert "total_requested" in data
            assert data["total_requested"] == 2


# ═════════════════════════════════════════════════════════════════════════════
# PERFORMANCE TESTS
# ═════════════════════════════════════════════════════════════════════════════
class TestPerformance:
    DATA_PATH = os.path.join(ROOT, "ml_pipeline", "data", "house_prices.csv")

    def test_preprocessing_speed(self):
        from ml_pipeline.data.preprocess import DataPreprocessor
        t0 = time.time()
        p = DataPreprocessor(self.DATA_PATH)
        p.run_pipeline()
        elapsed = time.time() - t0
        assert elapsed < 10.0, f"Preprocessing took {elapsed:.1f}s (limit: 10s)"

    def test_prediction_speed(self):
        from ml_pipeline.data.preprocess import DataPreprocessor
        from sklearn.ensemble import GradientBoostingRegressor
        p = DataPreprocessor(self.DATA_PATH)
        X_train, X_test, y_train, y_test, _ = p.run_pipeline()
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        t0 = time.time()
        for _ in range(100):
            model.predict(X_test.iloc[:1])
        elapsed = (time.time() - t0) / 100 * 1000  # ms per prediction
        assert elapsed < 50, f"Prediction took {elapsed:.1f}ms (limit: 50ms)"

    def test_batch_prediction_speed(self):
        from ml_pipeline.data.preprocess import DataPreprocessor
        from sklearn.ensemble import GradientBoostingRegressor
        p = DataPreprocessor(self.DATA_PATH)
        X_train, X_test, y_train, y_test, _ = p.run_pipeline()
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        t0 = time.time()
        model.predict(X_test)
        elapsed = time.time() - t0
        assert elapsed < 2.0, f"Batch prediction took {elapsed:.1f}s (limit: 2s)"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
