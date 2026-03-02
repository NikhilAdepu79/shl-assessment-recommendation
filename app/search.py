import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading FAISS index...")
index = faiss.read_index("data/faiss_index.bin")

print("Loading metadata...")
df = pd.read_csv("data/shl_products_with_embeddings.csv")

def search(query, top_k=5):
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    results = df.iloc[indices[0]]

    return results[["name", "test_type", "remote_support"]]

if __name__ == "__main__":
    while True:
        q = input("Enter query: ")
        results = search(q)
        print(results)