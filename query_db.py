import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import re

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY not set")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# chroma vector store
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

print(f"Chunks in store: {vector_store._collection.count()}\n")


# run test query and inspect chunks
def inspect(query, k=5):
    results = vector_store.similarity_search_with_score(query, k=k)
    rank = 1
    for doc, score in results:
        meta = doc.metadata
        print(f"\n--- Rank {rank} | distance {score:.4f} ---")
        print(f"source: {meta.get('source_file')} "
              f"p.{meta.get('page_number')} "
              f"({meta.get('year')} {meta.get('paper_code')})")
        print(f"length: {len(doc.page_content)} chars")
        print("-" * 40)
        print(doc.page_content)
        rank += 1


test_queries = [
    "circle theorems",                    # broad topic
    "find the area of the shaded region", # phrasing that appears exactly in the doc
    "question about standard form",       # topic the paper words differently
    "Paper 1H June 2023",                 # metadata, not content
    "simultaneous equations",             # topic
]

if __name__ == "__main__":
    for que in test_queries:
        inspect(que)
