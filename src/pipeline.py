"""
Full data pipeline:
  Step 1 – Scrape raw listings from ikman.lk
  Step 2 – Enrich each listing with detailed specs
  Step 3 – Preprocess / clean the enriched data
  Step 4 – Train CatBoost model + generate all plots

Run from the project root:
    python src/pipeline.py
"""
import os
import sys
import argparse
import pandas as pd

def step_scrape(pages=100):
    print("\n" + "="*50)
    print("STEP 1: Scraping raw listings")
    print("="*50)
    from scraper import scrape_ikman_ads
    df = scrape_ikman_ads(num_pages=pages, save_every=10, output_path='data/raw_listings.csv')
    df.drop_duplicates(subset=['link']).to_csv('data/raw_listings.csv', index=False)
    print(f"Raw listings saved: {len(df)} rows")

def step_enrich():
    print("\n" + "="*50)
    print("STEP 2: Enriching listings with detail pages")
    print("="*50)
    # detail_scraper __main__ block handles resume logic — just exec it
    import runpy
    runpy.run_path('src/detail_scraper.py', run_name='__main__')

def step_preprocess():
    print("\n" + "="*50)
    print("STEP 3: Preprocessing enriched data")
    print("="*50)
    sys.path.insert(0, 'src')
    from preprocess import clean_data
    df = pd.read_csv('data/enriched_listings.csv')
    cleaned = clean_data(df)
    cleaned.to_csv('data/processed_listings.csv', index=False)
    print(f"Processed dataset saved: {len(cleaned)} rows")
    print(cleaned.describe())

def step_train():
    print("\n" + "="*50)
    print("STEP 4: Training model")
    print("="*50)
    sys.path.insert(0, 'src')
    from train import train_model
    train_model('data/processed_listings.csv')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Car price estimator pipeline")
    parser.add_argument('--start', type=int, default=1,
                        help="Step to start from (1=scrape, 2=enrich, 3=preprocess, 4=train)")
    parser.add_argument('--pages', type=int, default=100,
                        help="Number of pages to scrape (default 100 ≈ 2000 listings)")
    args = parser.parse_args()

    steps = {
        1: lambda: step_scrape(args.pages),
        2: step_enrich,
        3: step_preprocess,
        4: step_train,
    }

    for num, fn in steps.items():
        if num >= args.start:
            fn()

    print("\nPipeline complete.")
