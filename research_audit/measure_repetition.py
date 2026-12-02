import json
import numpy as np
from src.rag_project.search import load_vector_store, get_mark_scheme_for
#how often does edexcel recycle nearly identical questions across years

#opens db on disk
vs = load_vector_store()
#get chroma dbs collection directly
data = vs._collection.get(
    #filters out mark schemes
    where={"doc_type": "question_paper"},
    include=["embeddings", "documents", "metadatas"],
)
#converts embedings into np array and normalizes
embs = np.array(data["embeddings"], dtype=np.float32)
embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
metas, docs = data["metadatas"], data["documents"]

sim_matrix = embs @ embs.T
#store the similiarty and matching questions
matches = []

for i, meta_i in enumerate(metas):
    cross_year = [
        (float(sim_matrix[i, j]), j)
        for j, meta_j in enumerate(metas)
        #ignore same year questions
        if meta_j["year"] != meta_i["year"]
    ]
    #stores the single best match and then sorts for all mbest matcjes
    best_sim, best_j = max(cross_year, key=lambda x: x[0])
    matches.append((best_sim, i, best_j))

matches.sort(reverse=True)
#similairty cutoffs
for thresh in [0.80, 0.85, 0.90]:
    pct = 100 * sum(1 for s, _, _ in matches if s >= thresh) / len(metas)
    print(f"Cross-year match >= {thresh:.2f}: {pct:.1f}% of questions")

# Save top 30 most repetitive pairs to inspect their PNGs & mark schemes
top_pairs = []
for sim, i, j in matches[:30]:
    mi, mj = metas[i], metas[j]
    top_pairs.append({
        "similarity": round(sim, 3),
        "q1": f"{mi['year']} Q{mi['question_number']} ({mi['marks']}m)",
        "q2": f"{mj['year']} Q{mj['question_number']} ({mj['marks']}m)",
        "q1_img": mi.get("image_path"),
        "q2_img": mj.get("image_path"),
        "ms1_img": get_mark_scheme_for(vs, mi["year"], mi["question_number"]),
        "ms2_img": get_mark_scheme_for(vs, mj["year"], mj["question_number"]),
        "q1_text": docs[i][:250],
        "q2_text": docs[j][:250],
    })

with open("research_audit/repetitive_pairs.json", "w") as f:
    json.dump(top_pairs, f, indent=2)
print("Saved top 30 pairs to research_audit/repetitive_pairs.json")