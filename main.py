"""
Real Estate Price Prediction — FastAPI Backend
Production-grade REST API with prediction, batch, health, and metrics endpoints.
"""
import os
import uuid
import pickle
import logging
import time
from datetime import datetime
from typing import Optional, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("real_estate_api")

# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Real Estate Price Prediction API",
    description="Production ML API for Indian real estate price predictions.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Simple in-memory metrics ───────────────────────────────────────────────────
_metrics = {
    "total_predictions": 0,
    "total_errors": 0,
    "total_latency_ms": 0.0,
    "start_time": datetime.now().isoformat(),
}

# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "production_model.pkl")
_model_bundle = None


def load_model():
    global _model_bundle
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _model_bundle = pickle.load(f)
        logger.info(f"Model loaded: {_model_bundle.get('name', 'Unknown')}")
    else:
        logger.warning(f"Model not found at {MODEL_PATH}. Run ml_pipeline/training/train.py first.")


@app.on_event("startup")
async def startup_event():
    load_model()
    logger.info("API server started.")


# ── Schemas ───────────────────────────────────────────────────────────────────
class PropertyRequest(BaseModel):
    area: float = Field(..., gt=0, description="Area in square feet")
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=1, le=5, description="Number of bathrooms")
    age: int = Field(..., ge=0, le=100, description="Property age in years")
    location: str = Field(..., description="Location: City Center | Suburb | Rural")
    property_type: str = Field(..., description="Type: House | Apartment | Villa")

    @validator("location")
    def validate_location(cls, v):
        valid = {"City Center", "Suburb", "Rural"}
        if v not in valid:
            raise ValueError(f"location must be one of {valid}")
        return v

    @validator("property_type")
    def validate_property_type(cls, v):
        valid = {"House", "Apartment", "Villa"}
        if v not in valid:
            raise ValueError(f"property_type must be one of {valid}")
        return v


class BatchRequest(BaseModel):
    properties: List[PropertyRequest] = Field(..., max_items=100)


class PredictionResponse(BaseModel):
    prediction_id: str
    timestamp: str
    predicted_price: float
    currency: str = "INR"
    confidence_interval: dict
    model_version: str
    metadata: dict


# ── Helper ────────────────────────────────────────────────────────────────────
def _predict_single(req: PropertyRequest) -> float:
    if _model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    model = _model_bundle["model"]
    preprocessor = _model_bundle["preprocessor"]

    # Mirror feature engineering from preprocess.py
    age = req.age
    area = req.area
    bedrooms = req.bedrooms
    bathrooms = req.bathrooms

    if age <= 5:
        age_group = "New"
    elif age <= 15:
        age_group = "Recent"
    elif age <= 30:
        age_group = "Mid"
    else:
        age_group = "Old"

    row = {
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age": age,
        "Location": req.location,
        "Property_Type": req.property_type,
        "bed_bath_ratio": bedrooms / (bathrooms + 1),
        "age_group": age_group,
        "total_rooms": bedrooms + bathrooms,
        "is_large": int(area > 2759),  # median from training
    }
    df = pd.DataFrame([row])

    # Encode categoricals using saved label encoders
    for col in ["Location", "Property_Type", "age_group"]:
        le = preprocessor.label_encoders.get(col)
        if le:
            try:
                df[col] = le.transform(df[col].astype(str))
            except Exception:
                df[col] = 0

    # Align columns to training feature order
    feature_cols = preprocessor.feature_columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    pred = float(model.predict(df)[0])
    return pred


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "Real Estate Price Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/api/v1/health", tags=["Health"])
async def health():
    model_status = "loaded" if _model_bundle else "not_loaded"
    return {
        "status": "healthy" if _model_bundle else "degraded",
        "model_status": model_status,
        "model_name": _model_bundle.get("name") if _model_bundle else None,
        "uptime_since": _metrics["start_time"],
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PropertyRequest):
    """Predict the price of a single property."""
    t0 = time.time()
    try:
        price = _predict_single(request)
        margin = price * 0.10
        latency_ms = (time.time() - t0) * 1000
        _metrics["total_predictions"] += 1
        _metrics["total_latency_ms"] += latency_ms

        return PredictionResponse(
            prediction_id=str(uuid.uuid4()),
            timestamp=datetime.now().isoformat(),
            predicted_price=round(price, 2),
            currency="INR",
            confidence_interval={
                "lower_bound": round(price - margin, 2),
                "upper_bound": round(price + margin, 2),
                "margin_percent": 10.0,
            },
            model_version="1.0.0",
            metadata={
                "area_sqft": request.area,
                "location": request.location,
                "property_type": request.property_type,
                "latency_ms": round(latency_ms, 1),
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        _metrics["total_errors"] += 1
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal prediction error.")


@app.post("/api/v1/batch", tags=["Prediction"])
async def batch_predict(request: BatchRequest):
    """Predict prices for multiple properties (max 100)."""
    t0 = time.time()
    results = []
    errors = []
    for i, prop in enumerate(request.properties):
        try:
            price = _predict_single(prop)
            margin = price * 0.10
            results.append({
                "index": i,
                "predicted_price": round(price, 2),
                "lower_bound": round(price - margin, 2),
                "upper_bound": round(price + margin, 2),
                "location": prop.location,
                "area": prop.area,
            })
        except Exception as e:
            errors.append({"index": i, "error": str(e)})

    latency_ms = (time.time() - t0) * 1000
    _metrics["total_predictions"] += len(results)
    return {
        "batch_id": str(uuid.uuid4()),
        "timestamp": datetime.now().isoformat(),
        "total_requested": len(request.properties),
        "total_predicted": len(results),
        "total_errors": len(errors),
        "results": results,
        "errors": errors,
        "latency_ms": round(latency_ms, 1),
    }


@app.get("/api/v1/metrics", tags=["Monitoring"])
async def get_metrics():
    """Return API usage metrics."""
    total = _metrics["total_predictions"]
    avg_latency = (_metrics["total_latency_ms"] / total) if total > 0 else 0
    return {
        "total_predictions": total,
        "total_errors": _metrics["total_errors"],
        "error_rate_pct": round(_metrics["total_errors"] / max(total, 1) * 100, 2),
        "avg_latency_ms": round(avg_latency, 1),
        "uptime_since": _metrics["start_time"],
        "model_loaded": _model_bundle is not None,
        "model_name": _model_bundle.get("name") if _model_bundle else None,
    }


@app.get("/api/v1/locations", tags=["Reference"])
async def get_locations():
    return {"locations": ["City Center", "Suburb", "Rural"]}


@app.get("/api/v1/property_types", tags=["Reference"])
async def get_property_types():
    return {"property_types": ["House", "Apartment", "Villa"]}
