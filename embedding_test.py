from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Employees get 12 days of casual leave.",
    "Employees can take twelve casual leaves.",
    "The company provides medical insurance."
]

embeddings = model.encode(sentences)

for i, embedding in enumerate(embeddings):
    print(f"Sentence {i + 1}")
    print("Vector size:", len(embedding))
    print(embedding[:5])
    print()