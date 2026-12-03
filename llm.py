
from transformers import pipeline


# Load LLM
generator = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct"
)


def generate_answer(question, context):

    prompt = f"""
You answer questions about company policies.

Use ONLY the Context.

Context:
{context}

Question:
{question}

Give ONLY the direct answer to the question.
Do not explain.
Do not repeat the context.
Do not add extra information.
Do not continue after answering.

If the answer is not in the Context, say:
I could not find this information in the provided document.

Answer:
"""

    result = generator(
        prompt,
        max_new_tokens=25,
        do_sample=False,
        return_full_text=False
    )

    answer = result[0]["generated_text"].strip()

    # Stop unwanted continuation
    stop_words = [
        "\nQuestion:",
        "\nContext:",
        "\nExplanation:",
        "\nIf",
        "\nNote:"
    ]

    for stop_word in stop_words:
        if stop_word in answer:
            answer = answer.split(stop_word)[0]

    return answer.strip()


if __name__ == "__main__":

    context = """
ABC Technologies Employee Policy

Full-time employees are entitled to 12 days
of casual leave per calendar year.
"""

    question = "How many casual leaves are allowed?"

    answer = generate_answer(
        question,
        context
    )

    print("\nQuestion:", question)
    print("\nAnswer:", answer)

