import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os

print("Loading product data...")
df = pd.read_csv("data/shl_products_detailed.csv")

# Remove NaN values to avoid crashes
df = df.fillna("")

# Create strong combined text for embedding
df["combined_text"] = (
    "Name: " + df["name"] + ". " +
    "Description: " + df["description"] + ". " +
    "Test Type: " + df["test_type"] + ". " +
    "Remote Support: " + df["remote_support"] + ". " +
    "Adaptive Support: " + df["adaptive_support"]
)

texts = df["combined_text"].tolist()

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
)

# Convert to float32 (required by FAISS)
embeddings = embeddings.astype("float32")

# Normalize for cosine similarity (important improvement)
faiss.normalize_L2(embeddings)

print("Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine after normalization
index.add(embeddings)

os.makedirs("data", exist_ok=True)
faiss.write_index(index, "data/faiss_index.bin")

print("Saving metadata...")
df.drop(columns=["combined_text"], inplace=True)
df.to_csv("data/shl_products_with_embeddings.csv", index=False)

print("Index built successfully.")