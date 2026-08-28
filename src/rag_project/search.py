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

load_dotenv()   # reads .env locally; on Render the vars are already set

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY not set")
#This function prevents a wanring cause by ChatGoogleGenerativeAI to be constructed on every single search
_llm = None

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
RELEVANCE_THRESHOLD = -5.0
#prodcution wont use rerank since it used too much ram so on and off switcj
#lets us keep its functionality for future purpose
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


def search_cached(vector_store, hybrid_retriever, query, k=5):
    r = get_redis()
    key = cache_key(query, k)

    if r:
        try:
            hit = r.get(key)
            if hit:
                result = json.loads(hit)
                result["cached"] = True 
                return result
        except Exception as e:
            print(f"Cache read failed: {e}")

   
    result = search(vector_store, hybrid_retriever, query, k=k)
    result["cached"] = False

    if r:
        try:
            r.set(key, json.dumps(result), ex=int(CACHE_TTL))
        except Exception as e:
            print(f"Cache write failed: {e}")

    return result

def clean_for_display(text):
    #removes the dots and things ruining formatting
    import re
    #turns 5 or more consectuive dots collapse
    text=re.sub()
    text = re.sub(r"\.{5,}", " ______ ", text)
    # Collapse the rest of the blamk lines
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()

_reranker = None

#this function keeps cross encoder import inside to its only used if the enable rerank method is true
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

def load_vector_store(persist_directory="./chroma_db"):
    """Opens an EXISTING store. Never creates or writes."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)


def load_all_documents(vector_store):
    stored = vector_store.get()
    return [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]

#exlucde mark schemes otherwise they duplicate topic vocabulary and crowd real results
def build_hybrid_retriever(vector_store, k=40):
    all_docs = load_all_documents(vector_store)
    questions_only = [
        d for d in all_docs
        if d.metadata.get("doc_type") == "question_paper"
    ]
    bm25 = BM25Retriever.from_documents(questions_only)
    bm25.k = k
    dense = vector_store.as_retriever(
        search_kwargs={"k": k, "filter": {"doc_type": "question_paper"}}
    )
    return EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])


def extract_filters(query):
    filters = {}
    cleaned = query
    year_match = YEAR_IN_QUERY.search(query)
    if year_match:
        filters["year"] = year_match.group(1)
        cleaned = cleaned.replace(year_match.group(0), "")
    marks_match = MARKS_IN_QUERY.search(query)
    if marks_match:
        filters["marks"] = int(marks_match.group(1))    # int, not str
        cleaned = cleaned.replace(marks_match.group(0), "")
    return cleaned.strip(), filters


def rerank_with_scores(query, docs, top_k=10):
    """Returns (doc, score) pairs we need the scores for the refusal check."""
    if not docs:
        return []
    #we just assign the max score to the docs so the encoder isnt doing anything
    if not ENABLE_RERANK:
        return [(doc, 1.0) for doc in docs[:top_k]]
    model = get_reranker()
    #the cross encoder needs a list of pairs [Query,Doc 1]
    pairs = [[query, doc.page_content] for doc in docs]
    scores = model.predict(pairs)
    # float() because predict returns numpy floats, which won't JSON-serialise
    #we zip the document with its score
    scored = [(doc, float(score)) for doc, score in zip(docs, scores)]
    #sort the score doc pairs
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def get_mark_scheme_for(vector_store, year, question_number):
    #exact metadata match so no embeddings involved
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
    if not results["documents"]:
        return None
    return results["documents"][0]


def format_context(docs):
    #turn documents and its metadata into a labelled block
    parts=[]
    #essentially spoon feeding the LLM with metadata and question text
    for i,doc in enumerate(docs,start=1):
        meta=doc.metadata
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


def search(vector_store,hybrid_retriever,query,k=5,fetch_k=30,include_mark_scheme=True):
    #cleans the query by extracting filters
    cleaned_query,filters=extract_filters(query)

    #use hybrid sesrch(keyword+embeddings) to grabe 30 questions
    #use python list comprehension to delete documents that dont match filters
    #increasing the initial fetch size for more accuracy
    effective_fetch=fetch_k*4 if filters else fetch_k
    candidates=hybrid_retriever.invoke(cleaned_query)[:effective_fetch]
    filters_relaxed=False
    if filters:
        
        filtered=[
            d for d in candidates
            if all(d.metadata.get(key)==value for key,value in filters.items())
        ]
        if filtered:
            candidates=filtered
        else:
            # Nothing matched the exact constraint. Better to answer with
            # relevant questions and say the filter was dropped than to
            # refuse entirely.
            filters_relaxed = True
            candidates = candidates[:fetch_k]

    #surviving candidates go to cross encoder
    scored=rerank_with_scores(cleaned_query,candidates,top_k=k)
    if not scored:
        return {
            "answer": "I couldn't find questions matching that in the papers I have.",
            "sources": [], "refused": True,
            "reason": "no candidates after filtering",
            "filters_applied": filters,
        }
    #we take the top score, if its less than the minimum to be relevant for eg if the user types Chocolate cake recipes
    #then its an off topic query and it shud cost us nothing
    top_score=scored[0][1]
    if ENABLE_RERANK and top_score < RELEVANCE_THRESHOLD:
        return {
            "answer": "I couldn't find questions matching that in the papers I have.",
            "sources": [], "refused": True,
            "reason": f"top relevance {top_score:.2f} below threshold {RELEVANCE_THRESHOLD}",
            "filters_applied": filters,
        }
    #once data passes all safety checks, we remove all scores and keep raw text
    #we format out answer prompt to gemini to writ ethe final answer
    #this is the generative part in RAG
    docs=[doc for doc, _ in scored]
    #without chain llm gives types.content blocks list whihc is rejected by pydantic so we parse it into a string
    chain = get_llm() | StrOutputParser()
    prompt = ANSWER_PROMPT.format(context=format_context(docs), question=query)
    answer_text = chain.invoke(prompt)

    

    #packages backend data for the frontend so we make a UI payload
    #If include mark scheme is true we do a graph hop to fetch the answer key
    sources=[]
    for doc, score in scored:
        meta=doc.metadata
        source={
            "year": meta["year"],
            "question_number": meta["question_number"],
            "marks": meta["marks"],
            "page": meta["page_number"],
            "chunk_id": meta["chunk_id"],
            "relevance": round(score, 3),
            "question_text": doc.page_content,
            "mark_scheme": None,
            "image_path": meta.get("image_path") or None,

        }
        if include_mark_scheme:
            ms=get_mark_scheme_for(vector_store,meta["year"],meta["question_number"])
            source["mark_scheme"]=ms[:800] if ms else None
        sources.append(source)

        #final return containing raw data payload(sources) and LLM answer
    return {
    "answer": answer_text, 
    "sources": sources, 
    "refused": False,
    "reason": None, 
    "filters_applied": filters,}
