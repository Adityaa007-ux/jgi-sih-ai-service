import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# Load problem statements
# ---------------------------------------------------------

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "problem_statements.json"

with open(DATA_FILE, "r", encoding="utf-8") as file:
    problems = json.load(file)


# ---------------------------------------------------------
# Load AI model
# ---------------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------------------------
# Prepare searchable text
# ---------------------------------------------------------

problem_texts = []

for item in problems:
    title = item.get("title", "")
    description = item.get("description", "")

    combined_text = f"{title}. {description}"
    problem_texts.append(combined_text)


# ---------------------------------------------------------
# Generate embeddings
# ---------------------------------------------------------

problem_embeddings = model.encode(
    problem_texts,
    convert_to_numpy=True
)


# ---------------------------------------------------------
# Search function
# ---------------------------------------------------------

def search_problems(query: str, top_k: int = 5):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        query_embedding,
        problem_embeddings
    )[0]

    ranked_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:

        problem = problems[index]

        score = float(similarities[index]) * 100

        results.append({
            "id": problem.get("id"),
            "title": problem.get("title"),
            "similarity_percentage": round(score, 2)
        })

    return results