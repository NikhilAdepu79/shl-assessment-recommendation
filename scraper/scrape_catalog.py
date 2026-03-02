import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os

BASE_URL = "https://www.shl.com"
CATALOG_URL = BASE_URL + "/products/product-catalog/"

headers = {
    "User-Agent": "Mozilla/5.0"
}

def scrape_individual_tests():
    links = set()

    # There are 32 pages for Individual Test Solutions
    for start in range(0, 12 * 32, 12):
        url = f"{CATALOG_URL}?start={start}&type=1&type=1"
        print("Fetching:", url)

        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, "html.parser")

        # find all <a> tags
        anchors = soup.find_all("a", href=True)

        for a in anchors:
            href = a["href"]

            # Filter out only product URLs
            if (
                "/products/product-catalog/" in href
                and href.rstrip("/") != CATALOG_URL.rstrip("/")
                and "start=" not in href
            ):
                full_url = BASE_URL + href if href.startswith("/") else href
                links.add(full_url)

        time.sleep(0.5)  # small delay to be polite

    return list(links)


def main():
    print("Starting clean scraping using direct pagination...")

    links = scrape_individual_tests()
    print("Total links found:", len(links))

    os.makedirs("data", exist_ok=True)
    df = pd.DataFrame({"url": links})
    df.to_csv("data/shl_catalog.csv", index=False)

    print("Saved to data/shl_catalog.csv")


if __name__ == "__main__":
    main()