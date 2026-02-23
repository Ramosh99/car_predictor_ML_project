# Local Used Car Price Estimator

## Overview
This project aims to estimate the fair market value of used cars in the local market using CatBoost and SHAP for explainability. The data is scraped from local classifieds (like Ikman.lk or Riyasewana).

## Project Structure
- `data/`: Raw and processed datasets.
- `notebooks/`: Exploratory Data Analysis (EDA) and initial model prototyping.
- `src/`: Source code for data scraping, preprocessing, and model training.
- `app/`: Streamlit web application for users.

## Features
- **Scraping:** 1,000–3,000 listings from local classifieds.
- **Model:** CatBoost for regression with categorical feature support.
- **Explainability:** SHAP waterfall plots to explain price predictions.
- **Frontend:** Interactive Streamlit dashboard.

## Setup
1. Create a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
