import json
from src.rag_project.search import load_vector_store

vs = load_vector_store()

# each entry: the query a teacher would type, and the metadata that
# defines a CORRECT answer for it. unlike the synthetic ones, these
# have MANY valid chunks - any of them counts as a hit.
FILTER_QUERIES = [
    ("5 mark questions from 2019",        {"year": "2019", "marks": 5}),
    ("3 mark questions from 2022",        {"year": "2022", "marks": 3}),
    ("questions from 2015 worth 4 marks", {"year": "2015", "marks": 4}),
    ("probability questions from 2021",   {"year": "2021"}),
    ("2018 questions about angles",       {"year": "2018"}),
    ("6 mark questions",                  {"marks": 6}),
]

with open("eval_set.json") as f:
    items = json.load(f)

# drop any manual entries from a previous run so this is re-runnable
items = [i for i in items if i.get("source") != "manual"]

for query, meta in FILTER_QUERIES:
    conditions = [{"doc_type": "question_paper"}]
    for key, value in meta.items():
        conditions.append({key: value})
    stored = vs.get(where={"$and": conditions})
    ids = [m["chunk_id"] for m in stored["metadatas"]]

    if not ids:
        print(f"SKIP (nothing matches): {query}")
        continue

    items.append({"query": query, "expected": ids, "source": "manual"})
    print(f"{query}  ->  {len(ids)} valid chunks")

with open("eval_set.json", "w") as f:
    json.dump(items, f, indent=2)

print(f"\neval_set.json now has {len(items)} items")