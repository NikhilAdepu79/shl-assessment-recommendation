import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os

headers = {
    "User-Agent": "Mozilla/5.0"
}


def map_test_type(letter):
    mapping = {
        "K": "Knowledge & Skills",
        "P": "Personality & Behavior",
        "A": "Ability & Aptitude",
        "C": "Competencies"
    }
    return mapping.get(letter.strip(), None)


def scrape_product_details(url):
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, "html.parser")

    # Name
    name = soup.find("h1").text.strip() if soup.find("h1") else None

    # Description
    meta_desc = soup.find("meta", {"name": "description"})
    description = meta_desc["content"].strip() if meta_desc else None

    # Duration
    duration = None
    duration_header = soup.find("h4", string="Assessment length")
    if duration_header:
        duration_p = duration_header.find_next("p")
        if duration_p:
            duration = duration_p.text.strip()

    # -------- TEST TYPE (STRICT EXTRACTION) --------
    test_type = None

    for p in soup.find_all("p"):
        if p.text.strip().startswith("Test Type"):
            key_span = p.find("span", class_="product-catalogue__key")
            if key_span:
                letter = key_span.text.strip()
                test_type = map_test_type(letter)
            break

    # -------- REMOTE TESTING --------
    remote_support = "No"

    for p in soup.find_all("p"):
        if p.text.strip().startswith("Remote Testing"):
            if p.find("span", class_="product-catalogue__key"):
                remote_support = "Yes"
            break

    return {
        "name": name,
        "url": url,
        "description": description,
        "duration": duration,
        "adaptive_support": None,
        "remote_support": remote_support,
        "test_type": test_type
    }


def main():
    print("Loading URLs...")
    df_urls = pd.read_csv("data/shl_catalog.csv")

    products = []

    for i, row in df_urls.iterrows():
        url = row["url"]
        print(f"Scraping {i+1}/{len(df_urls)}")

        try:
            data = scrape_product_details(url)
            products.append(data)
        except Exception as e:
            print("Error:", e)

        time.sleep(0.3)

    os.makedirs("data", exist_ok=True)

    df_products = pd.DataFrame(products)
    df_products.to_csv("data/shl_products_detailed.csv", index=False)

    print("Saved to data/shl_products_detailed.csv")


if __name__ == "__main__":
    main()