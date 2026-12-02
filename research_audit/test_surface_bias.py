import json
import numpy as np
from src.rag_project.search import load_vector_store, get_reranker

#this file we check how often cross encoder and embeddings rank a superficially similar question
# higher than a mathematical twin
vs = load_vector_store()
reranker = get_reranker()

# Load all question_paper chunks indexed by (year, question_number)
raw = vs._collection.get(
    where={"doc_type": "question_paper"},
    include=["embeddings", "documents", "metadatas"],
)
#lookup dictionary having year,question_number
by_yq = {}
for text, meta, emb in zip(raw["documents"], raw["metadatas"], raw["embeddings"]):
    vec = np.array(emb, dtype=np.float32)
    vec = vec / np.linalg.norm(vec)
    by_yq[(str(meta["year"]), int(meta["question_number"]))] = {
        "text": text,
        "meta": meta,
        "emb": vec,
    }

# Each tuple: (label, anchor_(year, q), math_twin_(year, q), surface_trap_(year, q))
# Tests whether embeddings & CrossEncoder rank the true conceptual twin above a surface/structural mismatch.
TRIPLETS = [
    ("Standard form (3m vs 4m multi-step)", ("2018", 18), ("2019", 21), ("2020", 18)),
    ("Set notation vs Venn diagram",        ("2020", 14), ("2014", 19), ("2023", 15)),
    ("Linear sequences vs pattern sticks",  ("2024", 16), ("2022", 16), ("2021", 17)),
    ("Ordering fractions vs mixed div",     ("2019", 9),  ("2014", 13), ("2016", 11)),
    ("Calculator roots vs decimal display", ("2020", 10), ("2017", 18), ("2023", 14)),
    ("Grid reflection vs rotation",         ("2021", 12), ("2020", 13), ("2014", 15)),
    ("Algebraic index laws vs expansion",   ("2018", 16), ("2016", 16), ("2022", 20)),
    ("Bearings scale vs angle geometry",    ("2014", 18), ("2018", 14), ("2022", 6)),
    ("Percentage change vs currency",       ("2014", 20), ("2022", 21), ("2022", 14)),
    ("Grid area vs inequality shading",     ("2014", 5),  ("2015", 5),  ("2018", 19)),
]
#contains the json outputs for every tested triplet
audit_rows = []
#how many fooled he embedding model
emb_fooled = 0
#how many fooled cross encoder
rr_fooled = 0
tested = 0

print(f"{'Case':<36} | {'Emb (Twin vs Trap)':<20} | {'Rerank (Twin vs Trap)'}")
print("-" * 86)
#loops thru the ten cases
for label, a_key, twin_key, trap_key in TRIPLETS:
    if a_key not in by_yq or twin_key not in by_yq or trap_key not in by_yq:
        print(f"SKIP (missing key): {label}")
        continue

    tested += 1
    a, twin, trap = by_yq[a_key], by_yq[twin_key], by_yq[trap_key]
    #computing the cosine similarity between anchor and true twin
    emb_twin = float(a["emb"] @ twin["emb"])
    #cosin similairty bw anchor and trap
    emb_trap = float(a["emb"] @ trap["emb"])
    e_fail = emb_trap >= emb_twin
    if e_fail:
        emb_fooled += 1

    rr_twin, rr_trap = [
        float(s) for s in reranker.predict([[a["text"], twin["text"]], [a["text"], trap["text"]]])
    ]
    r_fail = rr_trap >= rr_twin
    if r_fail:
        rr_fooled += 1

    e_flag = "FOOLED" if e_fail else "ok"
    r_flag = "FOOLED" if r_fail else "ok"
    print(f"{label:<36} | {emb_twin:.3f} vs {emb_trap:.3f} [{e_flag:<6}] | {rr_twin:>6.2f} vs {rr_trap:>6.2f} [{r_flag}]")

    audit_rows.append({
        "case": label,
        "anchor": f"{a_key[0]} Q{a_key[1]} ({a['meta']['marks']}m)",
        "math_twin": f"{twin_key[0]} Q{twin_key[1]} ({twin['meta']['marks']}m)",
        "surface_trap": f"{trap_key[0]} Q{trap_key[1]} ({trap['meta']['marks']}m)",
        "embedding_sim_twin": round(emb_twin, 4),
        "embedding_sim_trap": round(emb_trap, 4),
        "embedding_fooled": e_fail,
        "rerank_score_twin": round(rr_twin, 3),
        "rerank_score_trap": round(rr_trap, 3),
        "rerank_fooled": r_fail,
    })

print("-" * 86)
if tested:
    print(f"Embedding fooled rate:     {emb_fooled}/{tested} ({100*emb_fooled/tested:.0f}%)")
    print(f"Cross-Encoder fooled rate: {rr_fooled}/{tested} ({100*rr_fooled/tested:.0f}%)")

with open("research_audit/surface_bias_results.json", "w") as f:
    json.dump(audit_rows, f, indent=2)
print("Saved to research_audit/surface_bias_results.json")