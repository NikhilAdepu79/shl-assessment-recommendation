import requests

queries = [
    "java developer assessment",
    "personality assessment for managers",
    "aptitude test for fresh graduates",
    "cognitive ability test",
    "leadership competency assessment"
]

for q in queries:
    response = requests.get(
        "http://127.0.0.1:8000/recommend",
        params={"query": q, "top_k": 3}
    )

    print("\nQuery:", q)
    print(response.json())