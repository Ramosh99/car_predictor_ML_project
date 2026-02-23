import streamlit as st
import pandas as pd
import numpy as np
import os
from catboost import CatBoostRegressor
import shap
import matplotlib.pyplot as plt
import pickle

st.set_page_config(page_title="Used Car Price Estimator", layout="wide")

st.title("Local Used Car Price Estimator")
st.write("Predict fair market value using CatBoost & SHAP Explainability.")

# Load model
@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model('src/catboost_model.cbm')
    # Ensure plot dir exists
    import os; os.makedirs('src/plots', exist_ok=True)
    return model

@st.cache_data
def load_data():
    df = pd.read_csv('data/processed_listings.csv')
    return df

try:
    model = load_model()
    df = load_data()
    
    # Sidebar for user inputs
    st.sidebar.header("Car Features")
    
    make_options = sorted(df['make_clean'].unique())
    make = st.sidebar.selectbox("Make", make_options)
    
    model_options = sorted(df[df['make_clean'] == make]['model_clean'].unique())
    car_model = st.sidebar.selectbox("Model", model_options)
    
    year = st.sidebar.slider("Year of Manufacture", int(df['year'].min()), int(df['year'].max()), 2015)
    
    transmission_options = sorted(df['transmission'].unique())
    transmission = st.sidebar.selectbox("Transmission", transmission_options)
    
    fuel_options = sorted(df['fuel'].unique())
    fuel = st.sidebar.selectbox("Fuel type", fuel_options)
    
    location_options = sorted(df['location'].unique())
    location = st.sidebar.selectbox("Location", location_options)
    
    mileage = st.sidebar.number_input("Mileage (km)", value=50000, step=1000)
    engine = st.sidebar.number_input("Engine capacity (cc)", value=1000, step=100)
    
    # Prediction
    if st.sidebar.button("Estimate Price"):
        input_df = pd.DataFrame([{
            'make_clean': make,
            'model_clean': car_model,
            'year': year,
            'transmission': transmission,
            'fuel': fuel,
            'engine': engine,
            'mileage': mileage,
            'location': location
        }])

        prediction = model.predict(input_df)[0]
        st.subheader(f"Estimated Market Value: Rs. {prediction:,.0f}")

        st.write("### How this price was calculated (SHAP Waterfall Plot)")
        st.caption("Red bars push the price **up**, blue bars push it **down**. Values show the Rs. contribution of each feature.")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(input_df)
        fig, ax = plt.subplots(figsize=(10, 5))
        plt.sca(ax)
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(plt.gcf())
        plt.close('all')

    # ── Model Insights Section ──────────────────────────────────────────────────
    st.divider()
    st.subheader("Model Insights")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Feature Importance", "SHAP Summary", "Actual vs Predicted", "Partial Dependence"]
    )
    plot_map = {
        tab1: 'src/plots/feature_importance.png',
        tab2: 'src/plots/shap_summary.png',
        tab3: 'src/plots/residual_plot.png',
        tab4: 'src/plots/partial_dependence.png',
    }
    for tab, path in plot_map.items():
        with tab:
            if os.path.exists(path):
                st.image(path)
            else:
                st.info(f"Plot not generated yet. Run `python src/train.py` first.")

except FileNotFoundError:
    st.error("Model or data not found. Please run: `python src/train.py`")
except Exception as e:
    st.error(f"Error: {e}")
