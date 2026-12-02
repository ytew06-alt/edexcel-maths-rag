from fastapi import FastAPI, HTTPException
from .search import load_vector_store, build_hybrid_retriever, get_redis, cache_key, CACHE_TTL
import json
from .agentic import agentic_search
import os
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

# global app state so vector store and retriever stay in memory
state = {}

#preloads chromadb, builds hybrid retriever, handles redis cache and json validation
#serves the frontend and images

@asynccontextmanager
# load models before accepting traffic and clean up on shutdown
async def lifespan(app: FastAPI):
    print("Loading vector store...")
    state["vector_store"] = load_vector_store()
    print("Building hybrid retriever...")
    state["hybrid"] = build_hybrid_retriever(state["vector_store"])
    # a dummy query so model loads fast on first actual user query cuz no initialisation
    print("Booting up...")
    try:
        from .search import rerank_with_scores
        docs = state["hybrid"].invoke("algebra")[:3]
        rerank_with_scores("algebra", docs, top_k=3)
        print("Warm")
    except Exception as e:
        print(f"Warmup skipped: {e}")

    print("Ready")
    yield
    state.clear()

app = FastAPI(title="Edexcel Question Search", lifespan=lifespan)

# validate frontend input bounds
class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)

class Source(BaseModel):
    year: str
    question_number: int
    marks: int
    page: int
    chunk_id: str
    relevance: float
    mark_scheme_image: str | None = None
    image_path: str | None = None

class SearchResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    refused: bool
    reason: str | None = None
    trace: Optional[List[Dict[str, Any]]] = None
    attempts: Optional[int] = None
    filters_applied: dict = {}
    filters_relaxed: bool = False
    cached: bool = False

# show results immediately and fill in the summary later to reduce latency
class SummariseRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    chunk_ids: list[str]

# second endpoint for frontend, questions render first and this fetches summary
@app.post("/api/summarise")
def api_summarise(req: SummariseRequest):
    if "vector_store" not in state:
        raise HTTPException(status_code=503, detail="Still starting up")
    try:
        from .search import summarise_for_chunks
        return {"answer": summarise_for_chunks(
            state["vector_store"], req.query, req.chunk_ids
        )}
    except Exception as e:
        print(f"Summarise error: {e}")
        # if summary fails we still have the questions so return empty
        return {"answer": ""}

# health check endpoint for monitoring
@app.get("/api/health")
def health():
    vs = state.get("vector_store")
    return {
        "status": "ok" if vs else "loading",
        "chunks": vs._collection.count() if vs else 0
    }

@app.post("/api/search", response_model=SearchResponse)
def api_search(req: SearchRequest):
    if "hybrid" not in state:
        raise HTTPException(status_code=503, detail="Still starting up")

    # check redis cache first
    r = get_redis()
    key = cache_key(req.query, req.k)

    if r:
        try:
            saved = r.get(key)
            if saved:
                result = json.loads(saved)
                result["cached"] = True
                print(f"Cache HIT: {req.query!r}")
                return result
        except Exception as e:
            print(f"Cache read failed: {e}")

    try:
        result = agentic_search(
            state["vector_store"],
            state["hybrid"],
            req.query,
            k=req.k
        )
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500, detail="Search failed")

    result["cached"] = False

    # cache successful searches in redis (skip refusals so typos can be retried)
    if r and not result["refused"]:
        try:
            r.set(key, json.dumps(result), ex=int(CACHE_TTL))
        except Exception as e:
            print(f"Cache write failed: {e}")

    return result

# serve static assets and UI
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html")
