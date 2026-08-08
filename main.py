from fastapi import FastAPI
from pydantic import BaseModel

from models.similarity import find_similar_problems
from models.statement_search import search_problems
from models.duplicate_detection import check_duplicate


# =========================================================
# FastAPI Application
# =========================================================

app = FastAPI(
    title="JGI-SIH AI Service",
    description="AI services for the JGI-SIH Internal SIH Management Portal",
    version="1.0.0"
)


# =========================================================
# Request Model
# =========================================================

class SimilarityRequest(BaseModel):
    text: str


# =========================================================
# Similarity Classification
# =========================================================

def classify_similarity(score: float) -> str:

    if score >= 80:
        return "Highly Similar"

    elif score >= 60:
        return "Moderately Similar"

    elif score >= 40:
        return "Somewhat Similar"

    else:
        return "Low Similarity"


# =========================================================
# Recommendation Generator
# =========================================================

def generate_recommendation(score: float) -> str:

    if score >= 80:
        return (
            "Possible duplicate or highly similar problem statement. "
            "Review before approval."
        )

    elif score >= 60:
        return (
            "Moderately similar problem statement. "
            "Further review is recommended."
        )

    elif score >= 40:
        return (
            "Some similarity exists, but the problem may be "
            "sufficiently different."
        )

    else:
        return (
            "Low similarity. The problem statement appears "
            "relatively unique."
        )


# =========================================================
# Home Endpoint
# =========================================================

@app.get("/")
def home():

    return {
        "message": "JGI-SIH AI Service is running",
        "status": "success"
    }


# =========================================================
# Health Check Endpoint
# =========================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# =========================================================
# 1. Similarity Endpoint
# =========================================================

@app.post("/similarity")
def similarity(request: SimilarityRequest):

    results = find_similar_problems(request.text)

    updated_results = []

    for result in results:

        score = float(result["similarity_percentage"])

        updated_results.append({
            "id": result["id"],
            "title": result["title"],
            "similarity_percentage": score,
            "classification": classify_similarity(score),
            "recommendation": generate_recommendation(score)
        })

    return {
        "query": request.text,
        "total_matches": len(updated_results),
        "results": updated_results
    }


# =========================================================
# 2. Problem Statement Search Endpoint
# =========================================================

@app.post("/search")
def search(request: SimilarityRequest):

    results = search_problems(request.text)

    return {
        "query": request.text,
        "total_results": len(results),
        "results": results
    }


# =========================================================
# 3. Duplicate Detection Endpoint
# =========================================================

@app.post("/duplicate-check")
def duplicate_check(request: SimilarityRequest):

    result = check_duplicate(request.text)

    return {
        "query": request.text,
        **result
    }