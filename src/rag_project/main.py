from fastapi import FastAPI,HTTPException
from .search import load_vector_store, build_hybrid_retriever, search_cached
from .agentic import agentic_search
import os
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from typing import List, Dict, Any, Optional

#state holds the global application state, so heavy things like VectorDB and BM26 index in memory
#so user can use them without reloading
state={}



#a safe way to handle resources, so if I open something it will eventualyl close it
#async part means u can run it alongisde other processess at the same time
#it just guarantees AI models load before server opens and memory is cleared when server closes
@asynccontextmanager
#async means this process may take a while so u can run other user request while this process is happpening

async def lifespan(app:FastAPI):
    print("Loading vector store...")
    state["vector_store"] = load_vector_store()
    print("Building hybrid retriever...")
    state["hybrid"] = build_hybrid_retriever(state["vector_store"])
    #a dummy query so model loads fast on first actual user query cuz no initialisation
    print("Booting up...")
    try:
        from .search import rerank_with_scores
        docs = state["hybrid"].invoke("algebra")[:3]
        rerank_with_scores("algebra", docs, top_k=3)
        print("Warm")
    except Exception as e:
        print(f"Warmup skipped: {e}")
        

    print("Ready")
    #before yield everything like these above 5 lines executre as soon as server opens
    #yield then pauses eberything and keeps everything in memory
    #later on python can unpause this to run the things after yield ususally when server needs to close like here
    yield
    state.clear()

app = FastAPI(title="Edexcel Question Search", lifespan=lifespan)

#the structure of the front end prompt, must be 1-500 chars and 1-10 documents
#input validation prevents it from crashing model
#BaseModel is from pydantic, imposes restrictions whihc normal dict doesnt do
#Normal dict can just take any type, like "five" instead of 5 whihc is an issue
#this converts a "3" into int 3 etc so type conversion
#input validation also using Field and length
#generates automatic JSON error messahes why their input was blocked
class SearchRequest(BaseModel):
    query:str=Field(min_length=1,max_length=500)
    k: int=Field(default=5,ge=1,le=10)

#defines the strcuture of teh data that server will send to frontend
#ensures data returns in exact same format
class Source(BaseModel):
    year: str
    question_number: int
    marks: int
    page: int
    chunk_id: str
    relevance: float
    question_text: str
    mark_scheme: str | None = None
    image_path: str | None = None

class SearchResponse(BaseModel):
    answer: str
    sources:List[Dict[str,Any]]
    refused: bool
    reason: str | None = None
    trace: Optional[List[Dict[str,Any]]]=None
    attempts: Optional[int] = None
    filters_applied: dict = {}
    filters_relaxed: bool = False
    cached: bool = False


#endpoint is essentially like a door
#its needed when two different computers need to talk to each other over the internet
#for eh like is text is being received on the website etc
#get and post are http methods, get is when user is asking for info like cloud asks ur server if its alive, and ur server replies with ok
#post is for user to hand heavy data payload, and need to hand a JSON package validated with pydantic
@app.get("/api/health")
def health():
    #Render pings this to see if server alive
    vs=state.get("vector_store")
    return {
        #if vs is true when do ok else loading
        "status":"ok" if vs else "loading",
        #if vs is true do chunks: vs.col... else 0
        "chunks": vs._collection.count() if vs else 0
    }
#response model tells FastAPI to format response using the class we made ealrier
@app.post("/api/search",response_model=SearchResponse)
def api_search(req: SearchRequest):
    #we want to taken in user data but if server still booting up then error 503
    if "hybrid" not in state:
        raise HTTPException(status_code=503,detail="Still starting up")
    try:
        return agentic_search(
            state["vector_store"], 
            state["hybrid"], 
            req.query, 
            k=req.k
        )
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500,detail="Search failed")

#we tell FastAPI if the users web browser requests a static URL, go to my own computers static folder and get the file out
#post and get are dynamic, mount is static for files that dont change like database or html etc
app.mount("/static" , StaticFiles(directory="static"),name="static")

#when a user visits root URL "/" then we send them the html file
@app.get("/")
def index():
    return FileResponse("static/index.html")