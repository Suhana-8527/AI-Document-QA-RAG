
from fastapi import FastAPI
from rag import ask_question


# --------------------------------------------------
# Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="AI Document Q&A",
    description="RAG-based question answering from company documents",
    version="1.0"
)


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "AI Document Q&A API is running"
    }


# --------------------------------------------------
# Ask question endpoint
# --------------------------------------------------

@app.get("/ask")
def ask(question: str):

    answer = ask_question(question)

    return {
        "question": question,
        "answer": answer
    }

