# diagnose.py
from src.rag_project.search import load_vector_store, build_hybrid_retriever, rerank_with_scores, extract_filters

vector_store = load_vector_store()
hybrid = build_hybrid_retriever(vector_store, k=10)

should_work = [
    "simultaneous equations",
    "circle theorems",
    "interquartile range",
    "factorise fully",
    "find the area of the shaded region",
]
should_fail = [
    "hello",
    "quantum entanglement",
    "recipes for chocolate cake",
    "who won the world cup",
]

for label, queries in [("SHOULD WORK", should_work), ("SHOULD FAIL", should_fail)]:
    print(f"\n{'='*55}\n{label}\n{'='*55}")
    for q in queries:
        cleaned, filters = extract_filters(q)
        candidates = hybrid.invoke(cleaned)[:30]
        scored = rerank_with_scores(cleaned, candidates, top_k=3)
        if not scored:
            print(f"{'NO CANDIDATES':>16}  {q}")
            continue
        top_scores = ", ".join(f"{s:.2f}" for _, s in scored)
        top_doc = scored[0][0].metadata
        print(f"{top_scores:>28}  | {q}")
        print(f"{'':>28}    -> June {top_doc['year']} Q{top_doc['question_number']}")