
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. Load PDF
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
pdf_path = BASE_DIR / "Documents" / "company_employee_policy.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    page_text = page.extract_text()

    if page_text:
        text += page_text


# --------------------------------------------------
# 2. Split PDF into chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

print("Total chunks:", len(chunks))


# --------------------------------------------------
# 3. Load embedding model
# --------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------------------------
# 4. Create embeddings
# --------------------------------------------------

embeddings = model.encode(chunks)

embeddings = np.array(embeddings).astype("float32")


# --------------------------------------------------
# 5. Create FAISS index
# --------------------------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("Embeddings stored in FAISS.")


# --------------------------------------------------
# 6. Search documents with score
# --------------------------------------------------

def search_documents(question, k=1):

    question_embedding = model.encode([question])

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    distances, results = index.search(
        question_embedding,
        k
    )

    relevant_chunks = []

    for i, distance in zip(results[0], distances[0]):

        relevant_chunks.append({
            "text": chunks[i],
            "distance": float(distance)
        })

    return relevant_chunks


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    question = "How many casual leaves are allowed?"

    results = search_documents(question)

    print("\nQuestion:", question)

    for result in results:

        print("\n--------------------")

        print("Distance:", result["distance"])

        print("Chunk:")

        print(result["text"])

