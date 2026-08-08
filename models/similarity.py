import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Load the AI model
# --------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------------------------
# 2. Load problem statements
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "problem_statements.json"


with open(DATA_FILE, "r", encoding="utf-8") as file:
    problem_statements = json.load(file)


# --------------------------------------------------
# 3. Prepare text for each problem statement
# --------------------------------------------------

def get_problem_text(item):
    """
    Extract the best available text from a problem statement.
    """

    if item.get("description"):
        return item["description"]

    if item.get("problem_statement"):
        return item["problem_statement"]

    if item.get("statement"):
        return item["statement"]

    if item.get("title"):
        return item["title"]

    return ""


problem_texts = [
    get_problem_text(item)
    for item in problem_statements
]


# --------------------------------------------------
# 4. Create embeddings
# --------------------------------------------------

problem_embeddings = model.encode(problem_texts)


# --------------------------------------------------
# 5. Find similar problems
# --------------------------------------------------

def find_similar_problems(query: str, top_k: int = 5):

    query_embedding = model.encode([query])

    similarities = cosine_similarity(
        query_embedding,
        problem_embeddings
    )[0]

    results = []

    for index, score in enumerate(similarities):

        item = problem_statements[index]

        results.append({
            "id": item.get("id"),
            "title": item.get("title", "Untitled Problem"),
            "similarity_percentage": round(float(score) * 100, 2)
        })

    # Highest similarity first
    results.sort(
        key=lambda x: x["similarity_percentage"],
        reverse=True
    )

    # Return only top results
    return results[:top_k]