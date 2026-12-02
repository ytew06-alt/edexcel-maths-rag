# Edexcel IGCSE Maths Past Paper RAG Search

An agentic Retrieval-Augmented Generation (CRAG) search engine for Edexcel IGCSE Mathematics past paper questions and mark schemes.

## Features

- **Hybrid Retrieval**: Combines keyword search (BM25) with semantic dense embeddings (`gemini-embedding-001`) via LangChain's EnsembleRetriever.
- **Cross-Encoder Reranking**: Re-scores candidate documents using `cross-encoder/ms-marco-MiniLM-L-6-v2` for precise relevance.
- **Agentic Corrective Loop (CRAG)**:
  - **Relevance Grading**: Batched LLM grading evaluates if retrieved questions match the query topic.
  - **Query Rewriting**: Automatically rewrites failed or ambiguous queries into exam-style phrasing.
  - **Early Refusal**: Cheap off-topic rejection before invoking expensive LLM chains.
- **Visual Question & Mark Scheme Cards**: Extracts question and mark scheme snippets directly from exam PDFs and displays them side-by-side.
- **Redis Query Caching**: High-performance caching for repeated queries with automatic 1-hour TTL.
- **Production-Ready Docker Stack**: Includes FastAPI backend, Redis cache, and Nginx reverse proxy with IP rate-limiting.

---

## Architecture

```
User Query
    │
    ▼
[Redis Cache Check] ──(Hit)──► Return Cached Results
    │ (Miss)
    ▼
[Metadata Filter Extraction] (e.g., Year: 2023, Marks: 5)
    │
    ▼
[Hybrid Retrieval: BM25 + Chroma Vector DB]
    │
    ▼
[Cross-Encoder Reranking]
    │
    ├─► Top score < -15.0 ──► Early Refusal (Off-Topic)
    ├─► Top score > 3.0   ──► Skip grading (High confidence)
    │
    ▼
[Batched LLM Relevance Grading]
    │
    ├─► Score >= 0.4 ──► Return Relevant Questions
    └─► Score < 0.4  ──► Rewrite Query & Retry (Up to 2x)
    │
    ▼
[Background Summary Generation via /api/summarise]
```

---

## Getting Started

### Prerequisites

- Python 3.12+
- A Google Gemini API Key ([Google AI Studio](https://aistudio.google.com/))
- (Optional) Docker & Docker Compose for containerized deployment

### Local Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/ytew06-alt/edexcel-maths-rag.git
   cd edexcel-maths-rag
   ```

2. **Set up a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows:
   .\.venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   # or with uv:
   uv sync
   ```

4. **Configure environment variables**:
   Create a `.env` file in the project root (see `.env.example`):
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   REDIS_URL=redis://localhost:6379
   ENABLE_RERANK=true
   ```

5. **Run the server**:
   ```bash
   uvicorn src.rag_project.main:app --reload --host 127.0.0.1 --port 8000
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Running with Docker Compose

To run the complete production stack (FastAPI + Redis + Nginx):

```bash
docker compose up --build
```

Access the application at [http://localhost](http://localhost) (port 80).

---

## Project Structure

```
├── chroma_db/               # Pre-indexed Chroma vector database (490+ question chunks)
├── research_audit/          # Retrieval & generation audit scripts and JSON outputs
├── src/
│   └── rag_project/
│       ├── __init__.py
│       ├── agentic.py       # Corrective RAG loop (grading, rewriting, refusal)
│       ├── search.py        # Hybrid retriever, cross-encoder, Redis caching
│       ├── main.py          # FastAPI application routes & lifespan
│       └── diagnose.py      # Diagnostic script for query validation
├── static/
│   ├── index.html           # Frontend UI
│   ├── style.css            # Stylesheet
│   └── app.js               # Frontend client with async summary fetch
├── docker-compose.yaml      # Multi-container orchestration (App + Redis + Nginx)
├── Dockerfile               # Production Docker build
├── nginx.conf               # Nginx reverse proxy with rate limiting
├── ingest.py                # PDF parsing and vector DB indexing pipeline
├── query_db.py              # CLI utility to inspect database chunks
├── requirements.txt         # Pinned pip dependencies
└── pyproject.toml           # Project metadata and dependencies
```

---

## Evaluation & Diagnostics

- **Run Diagnostics**:
  ```bash
  python -m src.rag_project.diagnose
  ```
- **Inspect DB chunks**:
  ```bash
  python query_db.py
  ```
- **Run Full Ingestion / Re-indexing**:
  ```bash
  python ingest.py
  ```
