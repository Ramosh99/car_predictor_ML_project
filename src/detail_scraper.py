import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import re

def scrape_ad_details(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return {}
        
        soup = BeautifulSoup(response.text, 'lxml')
        # Get all text from the body to search for our keywords
        page_text = soup.get_text("|", strip=True)
        
        details = {}
        keywords = ['Brand', 'Model', 'Year of Manufacture', 'Condition', 'Transmission', 'Body type', 'Fuel type', 'Engine capacity', 'Mileage']
        
        for kw in keywords:
            # Look for "Keyword:|Value" pattern in the pipe-separated text
            pattern = re.escape(kw) + r':\|([^|]+)'
            match = re.search(pattern, page_text)
            if match:
                details[kw] = match.group(1).strip()
            else:
                # Fallback: some might not have the pipe if they are in different elements
                pattern_no_pipe = re.escape(kw) + r':\s*([^|]+)'
                match = re.search(pattern_no_pipe, page_text)
                if match:
                    details[kw] = match.group(1).strip()
                    
        return details
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return {}

if __name__ == "__main__":
    import os
    raw_path = 'data/raw_listings.csv'
    output_path = 'data/enriched_listings.csv'
    save_every = 50  # checkpoint every 50 rows
    limit = 2000

    df = pd.read_csv(raw_path)
    print(f"Total raw ads available: {len(df)}")

    # Resume support: skip already-enriched links
    already_done = set()
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        already_done = set(existing['link'].dropna().tolist())
        enriched_data = existing.to_dict('records')
        print(f"Resuming: {len(already_done)} already enriched.")
    else:
        enriched_data = []

    count = len(already_done)
    total = min(limit, len(df))

    for i, row in df.iterrows():
        if count >= limit:
            break
        if row['link'] in already_done:
            continue
        if row.get('price', 0) == 0:
            continue

        print(f"[{count+1}/{total}] {row['title']}")
        details = scrape_ad_details(row['link'])

        row_dict = row.to_dict()
        row_dict.update(details)
        enriched_data.append(row_dict)
        already_done.add(row['link'])
        count += 1

        time.sleep(random.uniform(0.8, 2.0))

        # Checkpoint save
        if count % save_every == 0:
            pd.DataFrame(enriched_data).to_csv(output_path, index=False)
            print(f"  Checkpoint: {count} enriched rows saved.")

    enriched_df = pd.DataFrame(enriched_data)
    enriched_df.to_csv(output_path, index=False)
    print(f"\nDone. {len(enriched_df)} enriched ads saved to {output_path}")
    print("Columns found:", enriched_df.columns.tolist())
