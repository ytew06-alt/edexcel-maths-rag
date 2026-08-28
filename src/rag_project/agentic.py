import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from .search import extract_filters, rerank_with_scores, format_context, get_mark_scheme_for, get_llm, ANSWER_PROMPT
MAX_RETRIES=2 #total = 1 initial + 2 retries
PASS_THRESHOLD=0.4

GRADE_PROMPT = """Grade whether each retrieved exam question is relevant to the search.
SEARCH: {query}

{documents}

For each numbered question, answer YES or NO.
Return ONLY a comma-separated list in order, e.g: YES,NO,YES,YES,NO"""

def grade_documents_batched(query,docs):
    #no relevant doc found so return 0 score
    if not docs:
        return [], 0.0

    #formatting the prompt data
    #labels each document 1 , 2 , 3
    #gives the first 600 characters since we only need to know the relevant topic and not the entire questions for relevance
    #speeds up the response
    doc_block= "\n\n".join(
        f"[{i}] {doc.page_content[:600]}" for i,doc in enumerate(docs,start=1)
    )
    #llm outpit parsed into astring
    chain=get_llm() | StrOutputParser()
    try:
        #invoke gives prompt to gemini
        #this variable now hold YES, NO ,YES ,YES ,NO
        raw=chain.invoke(GRADE_PROMPT.format(query=query,documents=doc_block))
        #turn this string into a list of yes and no 
        #if llm gives yes. or YES or "YES  " then this method stull works
        verdicts=[v.strip().upper().startswith("Y") for v in raw.split(",")]
    except Exception as e:
        print(f"Batch Grading failed: {e}")
        return docs,1.0
    if len(verdicts) != len(docs):
        print(f"Expected {len(docs)} verdicts, got {len(verdicts)} - keeping all")
        return docs, 1.0
    #matches each doc with its corresponding truth value
    #if ok takes only the ones with true
    relevant= [doc for doc, ok in zip(docs,verdicts) if ok]
    #calculates percentage that passes
    score=len(relevant)/len(docs)

    #logs for docker
    print(f"  graded: {len(relevant)}/{len(docs)} relevant (score {score:.2f})")
    #returning the filtered list of docs and final score to the agentic search loop to decide if a retry is neeeded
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

Return only the rewritten search, nothing else."""


def rewrite_query(query):
    #rewriting a failed query 
    chain= get_llm() | StrOutputParser()
    try:
        new_query=chain.invoke(REWRITE_PROMPT.format(query=query)).strip()
        new_query=new_query.strip('"\'')
        print(f"  rewrote: {query!r} -> {new_query!r}")
        return new_query
    except Exception as e:
        print(f"Rewrite failed, keeping original: {e}")
        return query
#my existing search function has the retieveal logic however it also generated the LLM answer after it
#so here we stop at the retrieval part
def retrieve_once(vector_store, hybrid_retriever, query, k=5, fetch_k=30):
    cleaned_query,filters=extract_filters(query)
    #mutliply number of docs fethced by 4 to ensure larger buffer for removed documents
    effective_fetch=fetch_k*4 if filters else fetch_k
    #searches the chromaDB only using math concepts
    candidates = hybrid_retriever.invoke(cleaned_query)[:effective_fetch]
    #filter out mark schemes 
    candidates = [d for d in candidates if d.metadata.get("doc_type") == "question_paper"]
    filters_relaxed=False
    if filters:
        #if filters exist, take every doc with exact filters match from candidates
        filtered=[
            d for d in candidates
            if all(d.metadata.get(key) == value for key, value in filters.items())
        ]
        if filtered:
            candidates=filtered
        else:
            filters_relaxed= True
            candidates=candidates[:fetch_k]

    #with our surviving documents we now rank these using cross encoder
    scored=rerank_with_scores(cleaned_query,candidates,top_k=k)
    return scored,filters,filters_relaxed

#the corrective agent loop
#Retrieve
def agentic_search(vector_store,hybrid_retriever,query,k=5):
    #trace is to track logs
    trace=[]
    curr_query=query
    best_docs=[]
    best_score=0.0
    filtered=[]
    SKIP_GRADE_THRESHOLD=3.0

    #agentic loop, it calls retrieve function above and extracts the raw docs from the scored results of the previous pipeline
    for attempt in range(MAX_RETRIES + 1):
        print(f"\nAttempt {attempt + 1}: {curr_query!r}")
        scored,filters,filters_relaxed=retrieve_once(vector_store,hybrid_retriever,curr_query,k=k)
        docs=[doc for doc, _ in scored]

        #if the top results from retrieval are all above grade thresho;d
        #retrieval worked and dont need to grade skip tp generation
        if scored and scored[0][1] > SKIP_GRADE_THRESHOLD:
            trace.append({
                "step": "decision",
                "action": "skip_grading",
                "reason": f"top score {scored[0][1]:.2f} > {SKIP_GRADE_THRESHOLD}",
            })
            best_dcos=docs
            break
        relevant,score=grade_documents_batched(curr_query,docs)
        #if the database did not retireve ANY documents
        #we rewrite the query asking the LLM to fix it, and then skips the loop and tries again
        if not docs:
            trace.append({"step": "retrieve",
                "attempt": attempt + 1,
                "query": curr_query,
                "result": "no documents found",})
            if attempt < MAX_RETRIES:
                curr_query=rewrite_query(curr_query)
                trace.append({"step": "rewrite", "new_query": curr_query})
                continue
            break

        relevant_docs,score=grade_documents_batched(curr_query,docs)
        trace.append({
            "step": "retrieve_and_grade",
            "attempt": attempt + 1,
            "query": curr_query,
            "retrieved": len(docs),
            "relevant": len(relevant_docs),
            "score": round(score, 2),
        })
        if score>best_score:
            best_score=score
            best_docs=relevant_docs
        if score >= PASS_THRESHOLD:
            trace.append({"step": "decision", "action": "proceed",
                          "reason": f"score {score:.2f} >= {PASS_THRESHOLD}"})
            break
        #if the score is still bad we have a retry left so we can rewrite again
        #if no retries left we log that we give up
        if attempt < MAX_RETRIES:
            trace.append({"step": "decision", "action": "retry",
                          "reason": f"score {score:.2f} < {PASS_THRESHOLD}"})
            curr_query=rewrite_query(curr_query)
            trace.append({"step": "rewrite", "new_query": curr_query})
        else:
            trace.append({"step": "decision", "action": "give_up",
                          "reason": "max retries reached"})
    if not best_docs:
        return {
            "answer": "I couldn't find questions matching that in the papers I have.",
            "sources": [], "refused": True,
            "reason": "no relevant documents after retries",
            "trace": trace, "attempts": attempt + 1,
        }
    #we take the surviving best docs, packages them into the prompt and asks gemini to write the final explanation
    #it still uses the original user query to addres what the user asked
    chain= get_llm() | StrOutputParser()
    prompt= ANSWER_PROMPT.format(context=format_context(best_docs),question=query)
    answer_text=chain.invoke(prompt)

    sources=[]
    for doc in best_docs:
        meta=doc.metadata
        ms = get_mark_scheme_for(vector_store, meta["year"], meta["question_number"])
        sources.append({"year": meta["year"],
            "question_number": meta["question_number"],
            "marks": meta["marks"],
            "page": meta["page_number"],
            "chunk_id": meta["chunk_id"],
            "relevance": 1.0,
            "question_text": doc.page_content,
            "mark_scheme": ms[:800] if ms else None,})

    return {
        "answer": answer_text, "sources": sources, "refused": False,
        "reason": None, "trace": trace, "attempts": attempt + 1,
    }
    



