from models.duplicate_detection import check_duplicate


query = (
    "Create an AI system that can identify diseases "
    "in crops from pictures of plant leaves."
)

result = check_duplicate(query)

print("\nDuplicate Detection Result:")
print(result)