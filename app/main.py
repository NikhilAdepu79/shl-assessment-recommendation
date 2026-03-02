from fastapi import FastAPI
import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

app = FastAPI()

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading FAISS index...")
index = faiss.read_index("data/faiss_index.bin")

print("Loading metadata...")
df = pd.read_csv("data/shl_products_with_embeddings.csv")

# Remove NaN values to prevent JSON errors
df = df.fillna("")


@app.get("/recommend")
def recommend(query: str, top_k: int = 5):
    try:
        # Encode query
        query_embedding = model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        # Normalize for cosine similarity (MUST match index build)
        faiss.normalize_L2(query_embedding)

        # Search
        distances, indices = index.search(query_embedding, top_k)

        results = df.iloc[indices[0]]

        output = []

        for rank, (_, row) in enumerate(results.iterrows(), start=1):
            output.append({
                "rank": rank,
                "name": row["name"],
                "url": row["url"],
                "description": row["description"],
                "test_type": row["test_type"],
                "remote_support": row["remote_support"],
                "adaptive_support": row["adaptive_support"],
                "duration": row["duration"],
                "similarity_score": float(distances[0][rank - 1])
            })

        return {
            "query": query,
            "top_k": top_k,
            "recommendations": output
        }

    except Exception as e:
        return {"error": str(e)}