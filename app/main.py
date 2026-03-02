from fastapi import FastAPI
import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

app = FastAPI()

# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load data
df = pd.read_csv("data/shl_products_detailed.csv")
df = df.fillna("")

# Build combined text
df["combined_text"] = (
    df["name"] + " " +
    df["description"] + " " +
    df["test_type"]
)

# Generate embeddings
embeddings = model.encode(
    df["combined_text"].tolist(),
    convert_to_numpy=True
).astype("float32")

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)


@app.get("/recommend")
def recommend(query: str, top_k: int = 5):
    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for i, idx in enumerate(indices[0]):
        row = df.iloc[idx]
        results.append({
            "rank": i + 1,
            "name": row["name"],
            "url": row["url"],
            "test_type": row["test_type"],
            "score": float(scores[0][i])
        })

    return {"query": query, "recommendations": results}