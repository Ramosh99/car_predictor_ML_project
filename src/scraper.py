import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import re

def parse_title(title):
    # Try to extract year (4 digits)
    year_match = re.search(r'\b(19|20)\d{2}\b', title)
    year = year_match.group(0) if year_match else None
    
    # Simple split for make/model
    parts = title.replace(year if year else "", "").strip().split(" ")
    make = parts[0] if len(parts) > 0 else None
    model = " ".join(parts[1:]) if len(parts) > 1 else None
    
    return make, model, year

def scrape_ikman_ads(num_pages=100, save_every=10, output_path='data/raw_listings.csv'):
    """
    Scrape used car listings from ikman.lk.
    num_pages=100 yields ~2000 listings (approx 20 ads/page).
    Saves incrementally every `save_every` pages to avoid data loss.
    """
    base_url = "https://ikman.lk"
    listings = []
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    ]
    consecutive_empty = 0

    for p in range(1, num_pages + 1):
        headers = {'User-Agent': random.choice(user_agents)}
        print(f"[Page {p}/{num_pages}] Total so far: {len(listings)}")
        url = f"{base_url}/en/ads/sri-lanka/cars?page={p}"
        try:
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code == 429:
                print("Rate limited. Sleeping 30s...")
                time.sleep(30)
                response = requests.get(url, headers=headers, timeout=15)
            if response.status_code != 200:
                print(f"Error {response.status_code} on page {p}, skipping.")
                consecutive_empty += 1
                if consecutive_empty >= 5:
                    print("5 consecutive failures. Stopping.")
                    break
                continue

            soup = BeautifulSoup(response.text, 'lxml')
            ad_elements = soup.find_all('li', class_=lambda x: x and 'gtm-normal-ad' in x.lower())

            if not ad_elements:
                # Try alternate selector
                ad_elements = soup.select('ul.list--3NxGO li')

            if not ad_elements:
                print(f"No ads found on page {p}")
                consecutive_empty += 1
                if consecutive_empty >= 5:
                    print("5 consecutive empty pages. Stopping early.")
                    break
                time.sleep(random.uniform(2, 4))
                continue

            consecutive_empty = 0
            page_count = 0
            for ad in ad_elements:
                try:
                    title_elem = ad.find('h2')
                    title = title_elem.text.strip() if title_elem else "N/A"

                    link_elem = ad.find('a', href=True)
                    link = base_url + link_elem['href'] if link_elem else "N/A"

                    price_elem = ad.find(class_=lambda x: x and 'price' in x.lower())
                    price_text = price_elem.text.strip() if price_elem else "0"
                    price = int(re.sub(r'[^\d]', '', price_text)) if price_text else 0

                    mileage_elem = ad.find(class_=lambda x: x and 'details' in x.lower())
                    mileage_text = mileage_elem.text.strip() if mileage_elem else "0"
                    mileage = int(re.sub(r'[^\d]', '', mileage_text)) if mileage_text else 0

                    loc_elem = ad.find(class_=lambda x: x and 'description' in x.lower())
                    location = loc_elem.text.replace(", Cars", "").strip() if loc_elem else "N/A"

                    make, model, year = parse_title(title)

                    if price > 0 and title != "N/A":
                        listings.append({
                            'title': title,
                            'make': make,
                            'model': model,
                            'year': year,
                            'price': price,
                            'mileage': mileage,
                            'location': location,
                            'link': link
                        })
                        page_count += 1
                except Exception as e:
                    print(f"  Error parsing ad: {e}")

            print(f"  + {page_count} ads collected from page {p}")

            # Incremental save
            if p % save_every == 0:
                pd.DataFrame(listings).to_csv(output_path, index=False)
                print(f"  Checkpoint saved: {len(listings)} total rows.")

            time.sleep(random.uniform(1.5, 3.0))

        except Exception as e:
            print(f"Request error on page {p}: {e}")
            time.sleep(5)

    df = pd.DataFrame(listings).drop_duplicates(subset=['link'])
    print(f"\nScraping complete. Total unique listings: {len(df)}")
    return df


if __name__ == "__main__":
    output = 'data/raw_listings.csv'
    df = scrape_ikman_ads(num_pages=100, save_every=10, output_path=output)
    df.to_csv(output, index=False)
    print(f"Final dataset: {len(df)} rows saved to {output}")
