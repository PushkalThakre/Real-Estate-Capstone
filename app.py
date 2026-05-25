"""
Real Estate Price Prediction — Streamlit Frontend Dashboard
Full interactive UI: single prediction, batch upload, market analytics.
"""
import os
import io
import json
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
st.set_page_config(
    page_title="🏠 Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    border-radius: 12px; padding: 20px; color: white; text-align: center;
  }
  .metric-card h2 { font-size: 2rem; margin: 0; }
  .metric-card p  { margin: 0; opacity: 0.85; font-size: 0.95rem; }
  .price-box {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    border-radius: 16px; padding: 30px; text-align: center; color: white;
  }
  .price-box h1 { font-size: 3rem; margin: 0; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def call_api(endpoint: str, payload: dict = None, method: str = "GET"):
    try:
        url = f"{API_BASE}{endpoint}"
        if method == "POST":
            r = requests.post(url, json=payload, timeout=10)
        else:
            r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to API. Is the backend running? (`uvicorn backend.api.main:app`)"
    except Exception as e:
        return None, str(e)


def fmt_inr(value: float) -> str:
    if value >= 1e7:
        return f"₹{value/1e7:.2f} Cr"
    elif value >= 1e5:
        return f"₹{value/1e5:.2f} L"
    return f"₹{value:,.0f}"


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/000000/real-estate.png", width=80)
st.sidebar.title("🏠 RE Price Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["🔮 Predict Price", "📦 Batch Predict", "📊 Market Analytics", "⚙️ System Health"],
)
st.sidebar.markdown("---")
health, _ = call_api("/api/v1/health")
if health:
    status = "🟢 Online" if health.get("status") == "healthy" else "🟡 Degraded"
    st.sidebar.markdown(f"**API Status:** {status}")
    st.sidebar.markdown(f"**Model:** `{health.get('model_name', 'N/A')}`")
else:
    st.sidebar.markdown("**API Status:** 🔴 Offline")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Single Prediction
# ═════════════════════════════════════════════════════════════════════════════
if page == "🔮 Predict Price":
    st.title("🔮 Real Estate Price Predictor")
    st.markdown("Fill in the property details to get an instant AI-powered price estimate.")

    col1, col2 = st.columns(2)
    with col1:
        area = st.slider("📐 Area (sq ft)", 500, 5000, 2000, 50)
        bedrooms = st.selectbox("🛏️ Bedrooms", [1, 2, 3, 4, 5], index=2)
        bathrooms = st.selectbox("🚿 Bathrooms", [1, 2, 3], index=1)
    with col2:
        age = st.slider("🏗️ Property Age (years)", 0, 50, 10)
        location = st.selectbox("📍 Location", ["City Center", "Suburb", "Rural"])
        property_type = st.selectbox("🏘️ Property Type", ["House", "Apartment", "Villa"])

    st.markdown("---")
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        payload = {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age": age,
            "location": location,
            "property_type": property_type,
        }
        with st.spinner("Predicting…"):
            result, err = call_api("/api/v1/predict", payload, "POST")

        if err:
            st.error(f"❌ {err}")
        else:
            price = result["predicted_price"]
            lb = result["confidence_interval"]["lower_bound"]
            ub = result["confidence_interval"]["upper_bound"]

            st.markdown(f"""
            <div class="price-box">
              <p style="font-size:1.1rem;opacity:0.9;">Estimated Market Price</p>
              <h1>{fmt_inr(price)}</h1>
              <p style="opacity:0.85;">Range: {fmt_inr(lb)} — {fmt_inr(ub)}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")
            c1, c2, c3 = st.columns(3)
            c1.metric("Price / sq ft", fmt_inr(price / area))
            c2.metric("Location", location)
            c3.metric("Latency", f"{result['metadata']['latency_ms']} ms")

            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=price / 1e6,
                title={"text": "Predicted Price (₹ M)"},
                gauge={
                    "axis": {"range": [0, 60]},
                    "bar": {"color": "#2a5298"},
                    "steps": [
                        {"range": [0, 15], "color": "#e8f5e9"},
                        {"range": [15, 35], "color": "#fff3e0"},
                        {"range": [35, 60], "color": "#fce4ec"},
                    ],
                },
                number={"suffix": "M", "valueformat": ".1f"},
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Batch Prediction
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📦 Batch Predict":
    st.title("📦 Batch Price Prediction")
    st.markdown("Upload a CSV with columns: `area, bedrooms, bathrooms, age, location, property_type`")

    sample_df = pd.DataFrame([
        {"area": 2000, "bedrooms": 3, "bathrooms": 2, "age": 10, "location": "City Center", "property_type": "House"},
        {"area": 1200, "bedrooms": 2, "bathrooms": 1, "age": 5,  "location": "Suburb",      "property_type": "Apartment"},
        {"area": 3500, "bedrooms": 4, "bathrooms": 3, "age": 20, "location": "Rural",        "property_type": "Villa"},
    ])
    st.download_button("📥 Download Sample CSV", sample_df.to_csv(index=False), "sample.csv", "text/csv")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head(10))

        if st.button("🚀 Run Batch Prediction", type="primary"):
            properties = df.to_dict("records")
            payload = {"properties": properties[:100]}  # cap at 100
            with st.spinner(f"Predicting {len(properties[:100])} records…"):
                result, err = call_api("/api/v1/batch", payload, "POST")

            if err:
                st.error(f"❌ {err}")
            else:
                res_df = pd.DataFrame(result["results"])
                res_df["predicted_price_cr"] = res_df["predicted_price"] / 1e7
                st.success(f"✅ Predicted {result['total_predicted']} properties.")
                st.dataframe(res_df)

                fig = px.histogram(res_df, x="predicted_price_cr", nbins=20,
                                   title="Price Distribution (₹ Crore)",
                                   labels={"predicted_price_cr": "Price (₹ Cr)"})
                st.plotly_chart(fig, use_container_width=True)

                csv = res_df.to_csv(index=False)
                st.download_button("📥 Download Predictions", csv, "predictions.csv", "text/csv")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Market Analytics
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Market Analytics":
    st.title("📊 Market Analytics Dashboard")

    # Load raw data for analytics
    data_path = os.path.join(
        os.path.dirname(__file__), "..", "ml_pipeline", "data", "house_prices.csv"
    )
    try:
        df = pd.read_csv(data_path)
        df["Price_Cr"] = df["Price"] / 1e7
        df["PricePerSqFt"] = df["Price"] / df["Area"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Properties", f"{len(df):,}")
        c2.metric("Avg Price", fmt_inr(df["Price"].mean()))
        c3.metric("Avg Area", f"{df['Area'].mean():,.0f} sq ft")
        c4.metric("Avg Price/sqft", fmt_inr(df["PricePerSqFt"].mean()))

        col1, col2 = st.columns(2)
        with col1:
            fig = px.box(df, x="Location", y="Price_Cr", color="Location",
                         title="Price Distribution by Location (₹ Cr)")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.scatter(df, x="Area", y="Price_Cr", color="Property_Type",
                             size="Bedrooms", hover_data=["Location"],
                             title="Area vs Price (₹ Cr)")
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            avg_loc = df.groupby("Location")["Price"].mean().reset_index()
            fig = px.bar(avg_loc, x="Location", y="Price", color="Location",
                         title="Average Price by Location")
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = px.scatter(df, x="Age", y="Price_Cr", color="Property_Type",
                             trendline="ols", title="Property Age vs Price")
            st.plotly_chart(fig, use_container_width=True)

    except FileNotFoundError:
        st.warning("Raw dataset not found. Showing demo charts only.")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — System Health
# ═════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ System Health":
    st.title("⚙️ System Health & Metrics")

    health, err = call_api("/api/v1/health")
    metrics, _ = call_api("/api/v1/metrics")

    if err:
        st.error(f"Cannot reach API: {err}")
    else:
        status_icon = "🟢" if health["status"] == "healthy" else "🟡"
        st.markdown(f"### API Status: {status_icon} {health['status'].upper()}")
        st.markdown(f"**Model Loaded:** {'✅' if health['model_status'] == 'loaded' else '❌'}")
        st.markdown(f"**Model Name:** `{health.get('model_name', 'N/A')}`")
        st.markdown(f"**Uptime Since:** {health.get('uptime_since', 'N/A')}")
        st.markdown("---")

        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Predictions", f"{metrics['total_predictions']:,}")
            c2.metric("Total Errors", f"{metrics['total_errors']}")
            c3.metric("Error Rate", f"{metrics['error_rate_pct']}%")
            c4.metric("Avg Latency", f"{metrics['avg_latency_ms']} ms")

        if st.button("🔄 Refresh"):
            st.rerun()
