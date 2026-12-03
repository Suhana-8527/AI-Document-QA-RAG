
from vector_search import search_documents
from llm import generate_answer


# Distance threshold
DISTANCE_THRESHOLD = 20


def ask_question(question):

    # Retrieve relevant document
    results = search_documents(
        question,
        k=1
    )

    # No result
    if not results:
        return "I could not find this information in the provided document."

    # Get best result
    best_result = results[0]

    distance = best_result["distance"]

    context = best_result["text"]

    print("FAISS distance:", distance)

    # Check relevance
    if distance > DISTANCE_THRESHOLD:

        return "I could not find this information in the provided document."

    # Generate answer
    answer = generate_answer(
        question,
        context
    )

    return answer


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    question = "How many casual leaves are allowed?"

    answer = ask_question(question)

    print("\nQuestion:", question)
    print("\nAnswer:", answer)

