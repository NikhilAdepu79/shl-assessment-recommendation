from fastapi import FastAPI
import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import uvicorn

app = FastAPI()

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading FAISS index...")
index = faiss.read_index("data/faiss_index.bin")

print("Loading metadata...")
df = pd.read_csv("data/shl_products_with_embeddings.csv")

# Prevent JSON errors
df = df.fillna("")


@app.get("/recommend")
def recommend(query: str, top_k: int = 5):
    try:
        # Encode query
        query_embedding = model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)

        distances, indices = index.search(query_embedding, top_k)

        results = df.iloc[indices[0]]

        output = []

        for i, (_, row) in enumerate(results.iterrows()):
            output.append({
                "rank": i + 1,
                "name": str(row["name"]),
                "url": str(row["url"]),
                "description": str(row["description"]),
                "test_type": str(row["test_type"]),
                "remote_support": str(row["remote_support"]),
                "adaptive_support": str(row["adaptive_support"]),
                "duration": str(row["duration"]),
                "similarity_score": float(distances[0][i])
            })

        return {
            "query": query,
            "recommendations": output
        }

    except Exception as e:
        return {"error": str(e)}


# Render PORT binding
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)