"""Streamlit demo UI for Used Car Price Estimator."""

import os
import requests
import streamlit as st
import pandas as pd
import plotly.express as px

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Used Car Price Estimator", page_icon="🚗", layout="centered")
st.title("🚗 Used Car Price Estimator")
st.caption("Powered by XGBoost · Trained on CarDekho data · Tracked with MLflow")

with st.sidebar:
    st.header("Model Info")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API online · Model v{health['model_version']}")
    except Exception:
        st.error("API unreachable")

st.subheader("Enter Car Details")

col1, col2 = st.columns(2)
with col1:
    car_name = st.text_input("Car Name", value="maruti swift")
    year = st.slider("Year of Manufacture", 1995, 2024, 2018)
    km_driven = st.number_input("Kilometers Driven", 0, 500_000, 45_000, step=1000)
    fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])

with col2:
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    owner = st.selectbox(
        "Owner",
        ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
    )

if st.button("Estimate Price", type="primary"):
    payload = {
        "Car_Name": car_name,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    }
    with st.spinner("Predicting…"):
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                price = data["predicted_price_inr"]
                st.success(f"### Estimated Price: ₹{price:,.0f}")
                st.caption(f"Model version: {data['model_version']}  |  Run ID: {data['run_id'][:8]}…")

                # Price range band (±15%)
                low, high = price * 0.85, price * 1.15
                df_band = pd.DataFrame({"": ["Price Range"], "Low": [low], "Mid": [price], "High": [high]})
                fig = px.bar(
                    df_band.melt(id_vars=""),
                    x="variable",
                    y="value",
                    color="variable",
                    labels={"value": "Price (₹)", "variable": ""},
                    color_discrete_map={"Low": "#1f77b4", "Mid": "#2ca02c", "High": "#d62728"},
                )
                fig.update_layout(showlegend=False, height=300)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"API error {resp.status_code}: {resp.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")
