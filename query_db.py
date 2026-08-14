import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from config import GEMINI_API_KEY
import re

os.environ['GOOGLE_API_KEY']=GEMINI_API_KEY
embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

#a univeral adaptor for the vector db so it can be used with any database company wihtout rewriting code
vector_store=Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

#list of headers and footers in edexcel papers that we dont need
print(f"Chunks in store: {vector_store._collection.count()}\n")



#running  query and judge its retrieval quality
def inspect(query, k=5):
    #takes our query and return top 5 closest chunks along with a score
    results=vector_store.similarity_search_with_score(query,k=k)
    rank=1
    for item in results:
        #each item in results list contains two elements doc and score
        doc=item[0]
        #mathematical distance score
        score=item[1]
        meta = doc.metadata
        meta = doc.metadata
        print(f"\n--- Rank {rank} | distance {score:.4f} ---")
        print(f"source: {meta.get('source_file')} "
              f"p.{meta.get('page_number')} "
              f"({meta.get('year')} {meta.get('paper_code')})")
        print(f"length: {len(doc.page_content)} chars")
        print("-" * 40)
        
        print(doc.page_content)
        
        # 4. Add 1 to our rank counter before the loop starts over
        rank+=1

test_queries=[
        "circle theorems",                    # broad topic
    "find the area of the shaded region", # phrasing that appears exactly in the doc
    "question about standard form",       # topic the paper words differently
    "Paper 1H June 2023",                 # metadata, not content
    "simultaneous equations",             # topic
        
    ]
for que in test_queries:
    inspect(que)
    input("\n[Press Enter for next query]")