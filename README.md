# AI-Document-QA-RAG

An end-to-end Retrieval-Augmented Generation (RAG) application that enables users to query and extract accurate, context-grounded answers from PDF documents through RESTful APIs.

## Architecture Overview

```text
PDF Document ──▶ Text Extraction & Chunking ──▶ Sentence Transformers (Embeddings)
                                                               │
                                                               ▼
Swagger UI / Client ◀── FastAPI REST API ◀── Qwen2.5 LLM ◀── FAISS Vector Search
```

## Tech Stack
* **Backend Framework:** Python, FastAPI, Uvicorn
* **Embeddings:** Sentence Transformers (Hugging Face)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Large Language Model:** Qwen2.5
* **API Testing:** Swagger UI

## Project Structure
```text
AI-Document-QA-RAG/
├── app.py               # FastAPI application and REST endpoints
├── rag.py               # End-to-end RAG orchestration pipeline
├── vector_search.py     # Embedding generation and FAISS index retrieval
├── llm.py               # Qwen2.5 model loading and prompt-grounded generation
├── embedding_test.py    # Embedding and similarity verification script
├── Documents/           # Sample PDF documents for ingestion
└── requirements.txt     # Project dependencies
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd AI-Document-QA-RAG
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the FastAPI server:**
   ```bash
   uvicorn app:app --reload
   ```

4. **Test via Swagger UI:**
   Open `http://127.0.0` in your browser to upload documents and test the question-answering endpoints.
