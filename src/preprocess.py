import pandas as pd
import numpy as np
import re

def clean_data(df):
    # Select important columns
    # Note: 'Brand', 'Model', 'Year of Manufacture', etc. come from enriched data
    cols_map = {
        'Brand': 'make_clean',
        'Model': 'model_clean',
        'Year of Manufacture': 'year',
        'Transmission': 'transmission',
        'Fuel type': 'fuel',
        'Engine capacity': 'engine',
        'Mileage': 'mileage',
        'price': 'price',
        'location': 'location'
    }
    
    # Use enriched columns if they exist, otherwise fall back to raw
    cleaned_df = pd.DataFrame()
    for raw_col, new_col in cols_map.items():
        if raw_col in df.columns:
            cleaned_df[new_col] = df[raw_col]
        elif new_col in df.columns:
            cleaned_df[new_col] = df[new_col]
            
    # Clean price
    cleaned_df['price'] = pd.to_numeric(cleaned_df['price'], errors='coerce')
    
    # Clean engine capacity (1,000 cc -> 1000)
    def clean_engine(val):
        if pd.isna(val): return np.nan
        match = re.search(r'([\d,]+)', str(val))
        if match:
            return float(match.group(1).replace(',', ''))
        return np.nan
    
    cleaned_df['engine'] = cleaned_df['engine'].apply(clean_engine)
    
    # Clean mileage (121,000 km -> 121000)
    def clean_mileage(val):
        if pd.isna(val): return np.nan
        match = re.search(r'([\d,]+)', str(val))
        if match:
            return float(match.group(1).replace(',', ''))
        return np.nan

    cleaned_df['mileage'] = cleaned_df['mileage'].apply(clean_mileage)
    
    # Clean year
    cleaned_df['year'] = pd.to_numeric(cleaned_df['year'], errors='coerce')
    
    # Drop rows with missing target or too many missing features
    cleaned_df = cleaned_df.dropna(subset=['price', 'make_clean', 'model_clean'])
    
    # Fill categorical NaNs with 'Unknown'
    cat_cols = ['make_clean', 'model_clean', 'transmission', 'fuel', 'location']
    for col in cat_cols:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].fillna('Unknown')
            
    # Fill numeric NaNs with median
    num_cols = ['year', 'engine', 'mileage']
    for col in num_cols:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
            
    return cleaned_df

if __name__ == "__main__":
    try:
        df = pd.read_csv('data/enriched_listings.csv')
        cleaned_df = clean_data(df)
        cleaned_df.to_csv('data/processed_listings.csv', index=False)
        print(f"Processed {len(cleaned_df)} rows.")
        print(cleaned_df.head())
    except FileNotFoundError:
        print("Waiting for scraper to finish...")
