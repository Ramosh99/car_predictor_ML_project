import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random

def scrape_ikman_page(page_num):
    url = f"https://ikman.lk/en/ads/sri-lanka/cars?page={page_num}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        print(f"Failed to fetch page {page_num}")
        return []
    
    soup = BeautifulSoup(response.text, 'lxml')
    listings = []
    
    # Based on general Ikman structure, ads are usually in <li> or <div> with specific classes
    ad_elements = soup.find_all('li', class_=lambda x: x and 'gtm-normal-ad' in x.lower())
    
    if not ad_elements:
        # Fallback to finding links that start with /en/ad/
        ad_elements = [a.find_parent('li') for a in soup.find_all('a', href=lambda x: x and '/en/ad/' in x)]
        ad_elements = [li for li in ad_elements if li]

    for ad in ad_elements:
        try:
            # Extracting title (Make, Model, Year)
            title_elem = ad.find('h2')
            if not title_elem:
                title_elem = ad.find(class_=lambda x: x and 'title' in x.lower())
            if not title_elem: continue
            title = title_elem.text.strip()
            
            # Extracting price
            price_elem = ad.find(class_=lambda x: x and 'price' in x.lower())
            price = price_elem.text.strip() if price_elem else "N/A"
            
            # Extracting details (Mileage, etc.)
            details_elem = ad.find(class_=lambda x: x and 'description' in x.lower())
            details = details_elem.text.strip() if details_elem else ""
            
            # Extracting location
            location_elem = ad.find(class_=lambda x: x and 'location' in x.lower())
            location = location_elem.text.strip() if location_elem else ""

            listings.append({
                'title': title,
                'price': price,
                'details': details,
                'location': location
            })
        except Exception as e:
            print(f"Error parsing ad: {e}")
            
    return listings

if __name__ == "__main__":
    all_listings = []
    for p in range(1, 3): # Scrape first 2 pages for testing
        print(f"Scraping page {p}...")
        listings = scrape_ikman_page(p)
        all_listings.extend(listings)
        time.sleep(random.uniform(1, 3))
    
    df = pd.DataFrame(all_listings)
    print(f"Scraped {len(df)} listings.")
    print(df.head())
    # df.to_csv('data/raw_test.csv', index=False)
