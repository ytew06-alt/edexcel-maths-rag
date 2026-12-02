import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from .search import (
    extract_filters,
    rerank_with_scores,
    format_context,
    get_mark_scheme_for,
    get_llm,
    ANSWER_PROMPT,
    ENABLE_RERANK,
    RELEVANCE_THRESHOLD
)

MAX_RETRIES = 2 #total = 1 initial + 2 retries
PASS_THRESHOLD = 0.4

GRADE_PROMPT = """Grade whether each retrieved exam question is relevant to the search.
SEARCH: {query}

{documents}

For each numbered question, answer YES or NO.
Return ONLY a comma-separated list in order, e.g: YES,NO,YES,YES,NO"""
#returns relevesny docuemnts and score
def grade_documents_batched(query, docs):
    if not docs:
        return [], 0.0

    # format prompt with first 600 chars of each doc to keep grading fast
    doc_block = "\n\n".join(
        f"[{i}] {doc.page_content[:600]}" for i, doc in enumerate(docs, start=1)
    )
    chain = get_llm() | StrOutputParser()
    try:
        raw = chain.invoke(GRADE_PROMPT.format(query=query, documents=doc_block))
        #turns yes no yes to true false true
        verdicts = [v.strip().upper().startswith("Y") for v in raw.split(",")]
    except Exception as e:
        print(f"Batch Grading failed: {e}")
        return docs, 1.0

    if len(verdicts) != len(docs):
        print(f"Expected {len(docs)} verdicts, got {len(verdicts)} - keeping all")
        return docs, 1.0
    #keep only the docd msrkeed as yes

    relevant = [doc for doc, ok in zip(docs, verdicts) if ok]
    #fraction of the retrieved documents that were relevant
    score = len(relevant) / len(docs)

    # logs for docker
    print(f"  graded: {len(relevant)}/{len(docs)} relevant (score {score:.2f})")
    return relevant, score


REWRITE_PROMPT = """A search over a database of Edexcel IGCSE Maths past paper questions returned poor results.

ORIGINAL SEARCH: {query}

Rewrite it to retrieve better. The database contains full exam question text.

Guidelines:
- Use the phrasing an exam question would actually use.
  "IQR" -> "interquartile range of these marks"
  "quadratics" -> "solve the quadratic equation"
- Expand abbreviations and add likely surrounding words.
- Keep it short (under 15 words).
- Do NOT add years or mark counts - those are handled separately.
- If the search is not about mathematics (e.g. general knowledge, cooking recipes, history, sports, conversational chat), return the search unchanged. Do not invent a maths problem from an off-topic query.

Return only the rewritten search, nothing else."""

#if a query scores badly we rewrite it in an attempt to imporve search scores
def rewrite_query(query):
    chain = get_llm() | StrOutputParser()
    try:
        new_query = chain.invoke(REWRITE_PROMPT.format(query=query)).strip()
        new_query = new_query.strip('"\'')
        print(f"  rewrote: {query!r} -> {new_query!r}")
        return new_query
    except Exception as e:
        print(f"Rewrite failed, keeping original: {e}")
        return query


# single retrieval step returning scored docs without generating final answer
def retrieve_once(vector_store, hybrid_retriever, query, k=5, fetch_k=30):
    cleaned_query, filters = extract_filters(query)
    # 4x buffer when filters are active
    effective_fetch = fetch_k * 4 if filters else fetch_k
    candidates = hybrid_retriever.invoke(cleaned_query)[:effective_fetch]
    # filter out mark schemes
    candidates = [d for d in candidates if d.metadata.get("doc_type") == "question_paper"]
    filters_relaxed = False
    if filters:
        filtered = [
            d for d in candidates
            if all(d.metadata.get(key) == value for key, value in filters.items())
        ]
        if filtered:
            candidates = filtered
        else:
            filters_relaxed = True
            candidates = candidates[:fetch_k]

    # rerank surviving candidates with cross-encoder
    scored = rerank_with_scores(cleaned_query, candidates, top_k=k)
    return scored, filters, filters_relaxed


# corrective agentic search loop (retrieve -> grade -> rewrite if needed)
def agentic_search(vector_store, hybrid_retriever, query, k=5):
    trace = []
    curr_query = query
    # we keep (doc, score) pairs now instead of bare docs so the real
    # rerank score survives all the way to the frontend
    best_scored = []
    best_score = 0.0
    filters = {}
    filters_relaxed = False
    attempt = 0
    SKIP_GRADE_THRESHOLD = 3.0

    for attempt in range(MAX_RETRIES + 1):
        print(f"\nAttempt {attempt + 1}: {curr_query!r}")
        scored, filters, filters_relaxed = retrieve_once(vector_store, hybrid_retriever, curr_query, k=k)

        # if database returned nothing, rewrite query immediately
        if not scored:
            trace.append({
                "step": "retrieve",
                "attempt": attempt + 1,
                "query": curr_query,
                "result": "no documents found",
            })
            if attempt < MAX_RETRIES:
                curr_query = rewrite_query(curr_query)
                trace.append({"step": "rewrite", "new_query": curr_query})
                continue
            break

        top_score = scored[0][1]
        print(f"  top rerank score: {top_score:.2f}")

        # cheap off topic refusal, this happens BEFORE any LLM call
        # so a junk query like "hello" costs us nothing instead of
        # burning 3 grades and 2 rewrites
        if ENABLE_RERANK and attempt == 0 and top_score < RELEVANCE_THRESHOLD:
            trace.append({
                "step": "decision",
                "action": "refuse",
                "reason": f"top relevance {top_score:.2f} < {RELEVANCE_THRESHOLD}"
            })
            return {
                "answer": "I couldn't find questions matching that in the papers I have.",
                "sources": [],
                "refused": True,
                "reason": f"top relevance {top_score:.2f} below threshold {RELEVANCE_THRESHOLD}",
                "trace": trace,
                "attempts": attempt + 1,
                "filters_applied": filters,
                "filters_relaxed": filters_relaxed,
            }

        # skip grading if top rerank score is very strong to save LLM calls
        if top_score > SKIP_GRADE_THRESHOLD:
            trace.append({
                "step": "decision",
                "action": "skip_grading",
                "reason": f"top score {top_score:.2f} > {SKIP_GRADE_THRESHOLD}",
            })
            best_scored = scored
            break

        # grade ONCE, this used to run twice per attempt which doubled the gemini bill
        docs = [doc for doc, _ in scored]
        relevant_docs, score = grade_documents_batched(curr_query, docs)
        trace.append({
            "step": "retrieve_and_grade",
            "attempt": attempt + 1,
            "query": curr_query,
            "retrieved": len(docs),
            "relevant": len(relevant_docs),
            "score": round(score, 2),
        })

        if score > best_score:
            best_score = score
            # match relevant docs back up with their scores using chunk_id
            relevant_ids = {d.metadata["chunk_id"] for d in relevant_docs}
            best_scored = [(d, s) for d, s in scored if d.metadata["chunk_id"] in relevant_ids]

        if score >= PASS_THRESHOLD:
            trace.append({
                "step": "decision",
                "action": "proceed",
                "reason": f"score {score:.2f} >= {PASS_THRESHOLD}"
            })
            break

        # if score is still low and retries remain, rewrite query
        if attempt < MAX_RETRIES:
            new_query = rewrite_query(curr_query)
            # the rewriter sometimes hands back the exact same string
            # retrying that is a guaranteed waste of two API calls
            if new_query.strip().lower() == curr_query.strip().lower():
                trace.append({
                    "step": "decision",
                    "action": "give_up",
                    "reason": "rewrite produced an identical query"
                })
                break
            trace.append({
                "step": "decision",
                "action": "retry",
                "reason": f"score {score:.2f} < {PASS_THRESHOLD}"
            })
            curr_query = new_query
            trace.append({"step": "rewrite", "new_query": curr_query})
        else:
            trace.append({
                "step": "decision",
                "action": "give_up",
                "reason": "max retries reached"
            })

    if not best_scored:
        return {
            "answer": "I couldn't find questions matching that in the papers I have.",
            "sources": [],
            "refused": True,
            "reason": "no relevant documents after retries",
            "trace": trace,
            "attempts": attempt + 1,
            "filters_applied": filters,
            "filters_relaxed": filters_relaxed,
        }

    sources = []
    for doc, score in best_scored:
        meta = doc.metadata
        ms_image = get_mark_scheme_for(
            vector_store, meta["year"], meta["question_number"]
        )
        sources.append({
            "year": meta["year"],
            "question_number": meta["question_number"],
            "marks": meta["marks"],
            "page": meta["page_number"],
            "chunk_id": meta["chunk_id"],
            "relevance": round(score, 3),
            "image_path": meta.get("image_path") or None,
            "mark_scheme_image": ms_image,
        })

    return {
        "answer": "", # empty because frontend fetches this in the background
        "sources": sources,
        "refused": False,
        "reason": None,
        "trace": trace,
        "attempts": attempt + 1,
        "filters_applied": filters,
        "filters_relaxed": filters_relaxed,
    }
