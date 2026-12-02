import json
import os
import time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from src.rag_project.search import load_vector_store, build_hybrid_retriever, get_llm, format_context
from src.rag_project.agentic import agentic_search

#this file tests if rag helps or hurts in generating brand new exam questions
#it makes a 4 mark question on zero shot, rag, anti template rag 
#then checks closest to real paper using vector distance
OUT_PATH = "research_audit/rag_generation_audit.json"

vs = load_vector_store()
hybrid = build_hybrid_retriever(vs)
llm = get_llm() | StrOutputParser()

with open("eval_set.json") as f:
    topics = [x["query"] for x in json.load(f) if x["source"] == "synthetic"][:20]

def get_docs_by_ids(chunk_ids):
    if not chunk_ids:
        return []
    res = vs.get(where={"chunk_id": {"$in": chunk_ids}})
    return [Document(page_content=t, metadata=m) for t, m in zip(res["documents"], res["metadatas"])]

def with_retry(fn, retries=3, delay=5):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt == retries - 1:
                print(f"  Failed after {retries} attempts: {e}")
                return None
            wait = delay * (attempt + 1)
            print(f"  API error ({type(e).__name__}), retrying in {wait}s...")
            time.sleep(wait)

def nearest_db_distance(text):
    # Embed only the question part (before any mark scheme) to match chroma_db
    q_only = text.split("Mark Scheme")[0].split("MARK SCHEME")[0].strip()[:1500]
    hits = with_retry(
        lambda: vs.similarity_search_with_score(q_only, k=1, filter={"doc_type": "question_paper"})
    )
    if not hits:
        return None, None
    doc, dist = hits[0]
    return round(float(dist), 4), f"{doc.metadata['year']} Q{doc.metadata['question_number']}"

# Resume from existing file if interrupted

#holds all the topic audit entries
results = []
done_topics = set()
#loads the existing entries and records every finished topic
if os.path.exists(OUT_PATH):
    with open(OUT_PATH) as f:
        results = json.load(f)
        done_topics = {r["topic"] for r in results}
#loops over the 20 topics
for topic in topics:
    if topic in done_topics:
        print(f"Skipping (already done): {topic}")
        continue
        #uses crag pipeline to retrieve 3 relevant past paper qs as referecne
    print(f"Testing: {topic}")
    rag_res = agentic_search(vs, hybrid, topic, k=3)
    ids = [s["chunk_id"] for s in rag_res["sources"]]
    ctx = format_context(get_docs_by_ids(ids))

    prompts = {
        "zero_shot": f"Write one Edexcel IGCSE Higher (1H) 4-mark maths question on: {topic}. Include a brief mark scheme.",
        "standard_rag": f"Using these past papers for syllabus/difficulty reference, write a NEW 4-mark Edexcel IGCSE 1H question on '{topic}'. Include a brief mark scheme.\n\n{ctx}",
        "anti_template_rag": f"Write a COMPLETELY NOVEL 4-mark Edexcel IGCSE 1H question on '{topic}'. You MUST NOT reuse the algebraic structure, setup, or solution steps of these past papers, while staying strictly inside the IGCSE syllabus. Include a brief mark scheme.\n\n{ctx}",
    }

    entry = {
        "topic": topic,
        "retrieved_refs": [f"{s['year']} Q{s['question_number']}" for s in rag_res["sources"]],
        "outputs": {},
    }
#loops thru the three generation strategies
    for mode, prompt in prompts.items():
        gen = with_retry(lambda p=prompt: llm.invoke(p)) or ""
        #measures the closest distance to past paper
        dist, closest = nearest_db_distance(gen) if gen else (None, None)
        entry["outputs"][mode] = {
            "text": gen,
            "closest_past_paper": closest,
            "db_distance": dist,
            "is_template_clone": None,
            "has_syllabus_or_difficulty_drift": None,
            "is_broken_or_unsolvable": None,
        }
        time.sleep(1.5)

    results.append(entry)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

print(f"Done! Saved {len(results)} topics to {OUT_PATH}")