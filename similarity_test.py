from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the AI model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Two sample SIH project ideas
idea_1 = """
AI-based system for detecting diseases in crops using images of plant leaves.
"""

idea_2 = """
A computer vision system that identifies agricultural plant diseases
from photographs of leaves.
"""


# Convert the ideas into numerical embeddings
embedding_1 = model.encode([idea_1])
embedding_2 = model.encode([idea_2])


# Calculate semantic similarity
similarity = cosine_similarity(embedding_1, embedding_2)[0][0]


# Convert to percentage
similarity_percentage = similarity * 100


print("Idea 1:")
print(idea_1)

print("\nIdea 2:")
print(idea_2)

print("\nSemantic Similarity:")
print(f"{similarity_percentage:.2f}%")