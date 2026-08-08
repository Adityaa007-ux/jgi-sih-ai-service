from models.similarity import (
    model,
    problem_statements,
    problem_embeddings
)

from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# Duplicate Detection
# --------------------------------------------------

def check_duplicate(query: str):
    """
    Check whether a new problem statement
    is similar to an existing problem statement.
    """

    # Generate embedding for the new query
    query_embedding = model.encode([query])

    # Calculate similarity with all existing problems
    similarities = cosine_similarity(
        query_embedding,
        problem_embeddings
    )[0]

    # Find the most similar problem
    best_index = similarities.argmax()
    best_score = float(similarities[best_index])

    matched_problem = problem_statements[best_index]

    similarity_percentage = round(best_score * 100, 2)

    # --------------------------------------------------
    # Classification
    # --------------------------------------------------

    if similarity_percentage >= 85:
        classification = "Duplicate"

        recommendation = (
            "A highly similar problem statement already exists. "
            "The submitted problem should be reviewed for duplication."
        )

    elif similarity_percentage >= 70:
        classification = "Potential Duplicate"

        recommendation = (
            "The problem statement is significantly similar to an "
            "existing problem. Manual review is recommended."
        )

    else:
        classification = "Not Duplicate"

        recommendation = (
            "No highly similar existing problem statement was found."
        )

    # --------------------------------------------------
    # Final response
    # --------------------------------------------------

    return {
        "is_duplicate": similarity_percentage >= 85,
        "similarity_percentage": similarity_percentage,
        "classification": classification,
        "matched_problem": {
            "id": matched_problem.get("id"),
            "title": matched_problem.get(
                "title",
                "Untitled Problem"
            )
        },
        "recommendation": recommendation
    }