import os
import re
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import hashlib
import json
import redis

load_dotenv()   # reads .env locally; on Render    the vars are already set

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY not set")

# singleton to avoid rebuilding ChatGoogleGenerativeAI on every call
_llm = None

#stores the gemini model to be used
def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            temperature=0,
            timeout=30,
        )
    return _llm

PAPER_CODE = "1H"
# checked thryu testing so it rejects only absurd queries
RELEVANCE_THRESHOLD = -15.0
# prodcution wont use rerank since it used too much ram so on and off switcj
# lets us keep its functionality for future purpose
ENABLE_RERANK = os.getenv("ENABLE_RERANK", "true").lower() == "true"

YEAR_IN_QUERY = re.compile(r"\b(20\d{2})\b")
MARKS_IN_QUERY = re.compile(r"(\d+)\s*marks?\b", re.IGNORECASE)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
CACHE_TTL = 3600            # seconds - cached answers expire after 1 hour

_redis = None


def get_redis():
    global _redis
    if _redis is None:
        try:
            _redis = redis.from_url(REDIS_URL, decode_responses=True)
            _redis.ping()  
            print("Connected to Redis")
        except Exception as e:
            print(f"Redis unavailable, running without cache: {e}")
            _redis = False   
    return _redis or None


def cache_key(query, k):
    raw = f"search::{query.lower().strip()}::{k}"
    return "rag:" + hashlib.sha1(raw.encode()).hexdigest()[:16]




_reranker = None

# this function keeps cross encoder import inside to its only used if the enable rerank method is true
def get_reranker():
    """
    Lazy singleton. The `import` is INSIDE the function on purpose - that
    defers loading PyTorch until the first actual rerank. With
    ENABLE_RERANK=false, torch is never imported at all.
    `global` lets us assign to the module-level _reranker from in here.
    """
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker
#opens the chroma vector database on the disl
def load_vector_store(persist_directory="./chroma_db"):
    """Opens an EXISTING store. Never creates or writes."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)

#pulls out the chunks from chroma db and puts them into langchain documents
#this is required for BM25 to be run in RAM
def load_all_documents(vector_store):
    stored = vector_store.get()
    return [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]

# exlucde mark schemes otherwise they duplicate topic vocabulary and crowd real results
#combines BM25 key word search and the vector data base search on questions
def build_hybrid_retriever(vector_store, k=40):
    #loads all the db chunks
    all_docs = load_all_documents(vector_store)
    questions_only = [
        d for d in all_docs
        #questions only
        if d.metadata.get("doc_type") == "question_paper"
    ]
    if not questions_only:
        raise RuntimeError("Vector store is empty! Please index exam papers before starting.")
    #to return top k matches
    bm25 = BM25Retriever.from_documents(questions_only)
    bm25.k = k
    
    dense = vector_store.as_retriever(
        search_kwargs={"k": k, "filter": {"doc_type": "question_paper"}}
    )
    #this merges both lists into 40% keywords and 60% semantic meaning
    return EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])

#seperates the filters like year and marks from the user query string
def extract_filters(query):
    filters = {}
    cleaned = query
    #searhces for a 20xx
    year_match = YEAR_IN_QUERY.search(query)
    if year_match:
        filters["year"] = year_match.group(1)
        #remoce year from the text so it doesnt effect the vector search
        cleaned = cleaned.replace(year_match.group(0), "")
    marks_match = MARKS_IN_QUERY.search(query)
    if marks_match:
        filters["marks"] = int(marks_match.group(1))    # int, not str
        cleaned = cleaned.replace(marks_match.group(0), "")
    return cleaned.strip(), filters

#scores and ranks candidate docs using cross encoder and saves the scores
def rerank_with_scores(query, docs, top_k=10):
    """Returns (doc, score) pairs we need the scores for the refusal check."""
    if not docs:
        return []
    # we just assign the max score to the docs so the encoder isnt doing anything
    if not ENABLE_RERANK:
        return [(doc, 1.0) for doc in docs[:top_k]]
    model = get_reranker()
    # the cross encoder needs a list of pairs [Query,Doc 1]
    pairs = [[query, doc.page_content] for doc in docs]
    scores = model.predict(pairs)
    # float() because predict returns numpy floats, which won't JSON-serialise
    scored = [(doc, float(score)) for doc, score in zip(docs, scores)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def get_mark_scheme_for(vector_store, year, question_number):
    # exact metadata match so no embeddings involved
    results = vector_store.get(
        where={
            "$and": [
                {"year": year},
                {"paper_code": PAPER_CODE},
                {"question_number": question_number},
                {"doc_type": "mark_scheme"},
            ]
        }
    )
    if not results["metadatas"]:
        return None
    return results["metadatas"][0].get("image_path") or None


def format_context(docs):
    # format questions and metadata into prompt block
    parts = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        header = (f"--- [{i}] June {meta['year']}, "
                  f"Question {meta['question_number']} "
                  f"({meta['marks']} marks) ---")
        parts.append(f"{header}\n{doc.page_content}")

    return "\n\n".join(parts)


ANSWER_PROMPT = """You are helping a maths teacher search a database of Edexcel IGCSE past paper questions.

The questions below were retrieved by a search system that has ALREADY matched them
to the teacher's request. Your job is to summarise WHICH questions were found and
what topic each covers.

RULES:
- Assume the retrieved questions ARE the answer. Describe them.
- Cite every question as [June YEAR, Q NUMBER].
- Only say "I couldn't find questions matching that in the papers I have."
  if the questions are about a COMPLETELY different subject area
  (e.g. the request is about cooking or history rather than mathematics).
- A request that specifies marks, year, or "any" is a filter, not a topic -
  the questions below already satisfy it.
- Be concise: list each question with its topic in one line.

RETRIEVED QUESTIONS:
{context}

TEACHER'S REQUEST: {question}

ANSWER:"""

#ai summary for the chunk ids that wre retirned by the seaxj
def summarise_for_chunks(vector_store, query, chunk_ids):
    if not chunk_ids:
        return ""
    #fetches the chunks with the given chunk ids
    results = vector_store.get(where={"chunk_id": {"$in": chunk_ids}})
    if not results["documents"]:
        return ""
    #wraps the chroma chnks into langhchain docs
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(results["documents"], results["metadatas"])
    ]
    # chroma returns them in arbitrary order - restore the ranking order
    order = {cid: i for i, cid in enumerate(chunk_ids)}
    docs.sort(key=lambda d: order.get(d.metadata.get("chunk_id"), 999))
    #invokes gemini and parses the output, formats the prompt with context + query
    chain = get_llm() | StrOutputParser()
    return chain.invoke(
        ANSWER_PROMPT.format(context=format_context(docs), question=query)
    )
