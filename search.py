import os
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

PAPER_CODE = "1H"
RELEVANCE_THRESHOLD = 0.0
#prodcution wont use rerank since it used too much ram so on and off switcj
#lets us keep its functionality for future purpose
ENABLE_RERANK = os.getenv("ENABLE_RERANK", "true").lower() == "true"

YEAR_IN_QUERY = re.compile(r"\b(20\d{2})\b")
MARKS_IN_QUERY = re.compile(r"(\d+)\s*marks?\b", re.IGNORECASE)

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


def build_hybrid_retriever(vector_store, k=10):
    all_docs = load_all_documents(vector_store)
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = k
    dense = vector_store.as_retriever(search_kwargs={"k": k})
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

Answer the teacher's request using ONLY the exam questions provided below.

RULES:
- Cite every question you mention as [June YEAR, Q NUMBER].
- If the provided questions do not match the request, say exactly:
  "I couldn't find questions matching that in the papers I have."
- Be concise. The teacher wants to know WHICH questions exist and why they match.

RETRIEVED QUESTIONS:
{context}

TEACHER'S REQUEST: {question}

ANSWER:"""


def search(vector_store,hybrid_retriever,query,k=5,fetch_k=30,include_mark_scheme=False):
    #cleans the query by extracting filters
    cleaned_query,filters=extract_filters(query)

    #use hybrid sesrch(keyword+embeddings) to grabe 30 questions
    #use python list comprehension to delete documents that dont match filters
    candidates=hybrid_retriever.invoke(cleaned_query)[:fetch_k]
    if filters:
        candidates=[
            d for d in candidates
            if all(d.metadata.get(key)==value for key,value in filters.items())
        ]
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
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
    prompt = ANSWER_PROMPT.format(context=format_context(docs), question=query)
    answer_text = llm.invoke(prompt).content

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
