import requests
from bs4 import BeautifulSoup
import sys

def inspect_details(url):
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(r.text, 'lxml')
        
        # Look for all spans and divs that might contain our data
        print("Inspecting URL: " + url + "\n")
        
        # Finding elements that contain typical labels
        keywords = ['Mileage', 'Transmission', 'Fuel type', 'Engine capacity', 'Year of Manufacture']
        for kw in keywords:
            element = soup.find(lambda tag: tag.name in ['span', 'div'] and kw in tag.get_text())
            if element:
                parent = element.parent
                print("--- Label: " + kw + " ---")
                print("TAG: " + element.name + ", CLASS: " + str(element.get('class')) + ", TEXT: " + element.get_text(strip=True))
                print("PARENT TAG: " + parent.name + ", PARENT CLASS: " + str(parent.get('class')))
                # Print siblings to see the value
                print("ALL TEXT in parent: " + parent.get_text('|', strip=True))
                print("\n")
        
    except Exception as e:
        print("Error: " + str(e))

if __name__ == "__main__":
    test_url = "https://ikman.lk/en/ad/toyota-vitz-2007-for-sale-colombo-3955"
    inspect_details(test_url)
