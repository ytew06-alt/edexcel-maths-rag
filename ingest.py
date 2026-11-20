import pymupdf #PyMuPDF that can extract text and images from PDFs
import os
from langchain_core.documents import Document #document is LangChain data container, holding text and metadata of the text
from langchain_text_splitters import RecursiveCharacterTextSplitter #splits text smartly to not cut out sentences
from langchain_chroma import Chroma #our vector database stored locally on the harddrive
from langchain_google_genai import GoogleGenerativeAIEmbeddings #numbers that represent the documents/chunks
import shutil
import re
import hashlib
import time
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from src.rag_project.agentic import agentic_search
import pymupdf
import os
import io
from PIL import Image

load_dotenv()

#Cross encoder needs 90MB RAM using pytorch, this varibale lets us turn it on and off



PAPER_CODE = "1H"
BATCH_SIZE = 25
EMBED_RPM_LIMIT=100
SAFETY_MARGIN=25
IMAGE_DIR="static/question_images"

NOISE_PATTERNS=[
    r"DO NOT WRITE IN THIS AREA",
    r"\*P\d+A\d+\*", #barcodes
    r"PhysicsAndMathsTutor\.com",
    r"\bPMT\b",
    r"\bTurn over\b",

]

def extract_question_image(pdf_path, question_text, q_num, chunk_id, year):
    #renders the area of the page thatcontains the question as a png
    #returns the path to the image or none if there is no image

    os.makedirs(IMAGE_DIR,exist_ok=True)
    out_name=f"{year}_Q{q_num}_{chunk_id}.png"
    #combines foder path and file name inot the final destination of where filew is saved
    out_path=os.path.join(IMAGE_DIR,out_name)

    #if image is alreafy extracted in a previous runm we skip generating it and use the already genersted one
    if os.path.exists(out_path):
        return f"/static/question_images/{out_name}"
    #opens the pdf to physicall search for the image
    doc=pymupdf.open(pdf_path)

    #takes the questin text and splits it into llines and filters out useliess lines
    #keeps lines why 20 characters only
    #takes the first 60 cgaracters from these lines whihc is unique
    #then we can search using those chars and take a pciture of the question accordingly
    #with our normal database retrieval we wud search best matching question, ie whihc quesiton matters
    #here we need to actually locate its position in the pdf ie where the question is drawn from
    lines =[l.strip() for l in question_text.split("\n") if len(l.strip())>20]
    if not lines:
        doc.close()
        return None
    search_text=lines[0][:60]
    #is an image saved flag
    saved=False
    #loops thru every page in the PDF
    for page_num in range(len(doc)):

        page=doc[page_num]
        #asks pymupdf to find the pixel coordinates of my text on this page
        hits=page.search_for(search_text)
        if not hits:
            #skip to next page
            continue
        #the y coordinate pixel where the top of the text is, 10 gives the sreenshot some extra space
        start_y=hits[0].y0 - 10
        #look for end of the question
        end_marker=page.search_for(f"(Total for Question {q_num}")
        if end_marker:
            end_y=end_marker[0].y1 + 10
        else:
            #if the question oges to another page then take look till the end of this page
            end_y=page.rect.height

        #taking the screenshot
        #this takes the rectangle box where the sc will be
        clip= pymupdf.Rect(0,start_y,page.rect.width,end_y)
        #prob took sc some random text so thats ignored
        if clip.height < 60:
            continue
        #the actual screenshot
        pix=page.get_pixmap(clip=clip,dpi=150)
        #save to our path
        pix.save(out_path)
        saved=True
        break
    doc.close()
    if not saved:
        return None
    return f"/static/question_images/{out_name}"



def clean_text(text):
    for pattern in NOISE_PATTERNS:
        text=re.sub(pattern,"",text) #re looks for junk text and replaces it with ""
    text=re.sub(r"\n\s*\n\s*\n+", "\n\n", text) #replaces much bigger empty spaces into double spaces
    return text

#this exact line indicates the end of questions, and we take the question numbers and marks store them as metadata
QUESTION_END = re.compile(r"\(Total for Question (\d+) is (\d+) marks?\)")

#given a character number find out which page its on
def page_for_position(pos, page_starts):
    page=1
    for start,num in page_starts:
        if start<=pos:
            page=num
        else:
            break
    return page

#prevents duplication within the database since each time this file is run, the same chunks aren't saved again - same content -> same ID
def make_chunk_id(paper_code, source_file, question_number):
    raw=f"{paper_code}::{source_file}::Q{question_number}"
    #16 hexadecimal ID
    return hashlib.sha1(raw.encode()).hexdigest()[:16]

#process the entire pdf together so if half of question 14 is on page 5 and half on page 6 that doesnt effect anything
def process_edexcel_pdf(pdf_path, year, paper_code, doc_type):
    doc=pymupdf.open(pdf_path)
    full_text=""
    page_starts=[]
    #
    for page_num in range(len(doc)):
        text=clean_text(doc[page_num].get_text("text"))
        #need page starts since turning everything into one massive strings we still need to save metadata
        #the list is like [(0, 1), (2500, 2), (5200, 3), (8100, 4)] page 1 starts at 2500 chars page 3 starts at 5200 etc
        page_starts.append((len(full_text),page_num + 1))
        full_text+=text+"\n"
    doc.close()

    source_file = os.path.basename(pdf_path)
    chunks=[]
    cursor=0 #where previous question ended

    #scans entire text string and scans for "Total for Question 2 is 13" statements indicating end of each question
    for match in QUESTION_END.finditer(full_text):
        q_num=int(match.group(1))
        marks=int(match.group(2))

        #splits the full text into a question based on start and end chars
        question_text=full_text[cursor:match.end()]
        #cursor tells us where last question ended
        start_pos=cursor
        cursor=match.end()

        #this section cuts out any general instructions that are between questions
        #like write your answers in the space provided

        #find the actual start of the question ignoring junk
        start_marker=re.compile(rf"^\s*{q_num}\s+", re.MULTILINE)
        found=start_marker.search(question_text)
        if found:
            question_text=question_text[found.start():]

        question_text=question_text.strip()
        if not question_text:
            continue
        chunk_id=make_chunk_id(paper_code,source_file,q_num)
        image_path=extract_question_image(pdf_path,question_text,q_num,chunk_id,year)
        #packages each question text into a LangChain Document and stores in chunks with metadata
        chunks.append(Document(
            page_content=question_text,
            metadata={
                "source_file": source_file,
                "page_number": page_for_position(start_pos, page_starts),
                "year": year,
                "paper_code": paper_code,
                "doc_type": doc_type,
                "question_number": q_num,
                "marks": marks,
                "chunk_id": make_chunk_id(paper_code, source_file, q_num),
                "image_path": image_path or "",
            }
        ))

    return chunks


def create_vector_db(chunks,persist_directory="./chroma_db"):
    """Full wipe-and-rebuild. Kept as a utility for a hard reset - NOT
    called automatically. Use ingest_folder() for normal runs."""
    if os.path.exists(persist_directory):
        print(f"Clearing old database at {persist_directory}")
        shutil.rmtree(persist_directory)
    embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
        ,persist_directory=persist_directory
    )
    print("Vector Database created and saved")
    return vector_store


# Matches your real files: "June 2018 QP.pdf" / "June 2017 MS.pdf"
FILENAME_PATTERN = re.compile(
    r"(?P<month>\w+)\s+(?P<year>\d{4})\s+(?P<type>QP|MS)",
    re.IGNORECASE
)

def parse_filename(filename):
    match=FILENAME_PATTERN.search(filename)
    if not match:
        return None

    return {
        "paper_code": PAPER_CODE,   # fixed - not present in the filename
        "month": match.group("month"),
        "year": match.group("year"),
        "doc_type": "mark_scheme" if match.group("type").upper() == "MS" else "question_paper",
    }

#looks for the question number on the left margin instead of the entire page since for Q12, 12 cud also be in the question itself
def find_question_rows(doc,q_num,left_col_fraction=0.15):
    #hold page num and Y coordinates of question
    start=None
    end=None
    #for every mark scheme
    for page_idx in range(len(doc)):
        page=doc[page_idx]
        #left col fraction tells to look only at first 15% of the page width ie left margin
        #limit is that boundary line
        limit=page.rect.width * left_col_fraction
        #grabs every word and its coordinates
        for w in page.get_text("words"):
            #x0 is how far left,y0 how far down, word is actual text
            x0,y0,word=w[0],w[1],w[4]
            if x0>limit:
                continue
            if start is None and word==str(q_num):
                start=(page_idx,y0)
            #to see where word ends we check till next q_num
            elif start is not None and word==str(q_num+1):
                end=(page_idx,y0)
                break
        if end:
            break
    if start is None:
        return None
    #edge case if we are on last question there is no next question
    #so end is bottom of the page
    if end is None:
        last_page=len(doc)-1
        end=(last_page,doc[last_page].rect.height)
    #returns start and end coordinates of each question
    return start[0],start[1],end[0],end[1]

#this function lets us take and glue two screenshots together if question starts and ends on a different page 
def render_region(doc, start_page, start_y, end_page, end_y, out_path, dpi=150):
    images=[]
    #loops thru the pages where this answer exists
    for page_idx in range(start_page,end_page+1):
        page=doc[page_idx]
        #if first page of the answer start at start else if on second page of answer then start at 0
        top = start_y if page_idx == start_page else 0
        #reverse logic applied for end
        bottom = end_y if page_idx == end_page else page.rect.height
        #provide 6 pixel padding so we dont slice thing in half
        top = max(0,top-6)
        bottom= min(page.rect.height,bottom+6)
        #very small box is probably a mistake or blank so skip
        if bottom-top<20:
            continue
        #generates the box of the iage
        clip=pymupdf.Rect(0,top,page.rect.width,bottom)
        #takes the screenshot and converts into t PNG
        pix=page.get_pixmap(clip=clip,dpi=dpi)
        images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
    if not images:
        return False
    #if one image no gluing needed we are done, save and exit
    if len(images)==1:
        images[0].save(out_path)
        return True
    #to glue the two images we create a blank white canvas of that size
    total_height=sum(im.height for im in images)
    total_width=max(im.width for im in images)
    combined=Image.new("RGB",(total_width,total_height),"white")

    y_offset=0
    for im in images:
        #paste the first image then moves the cursor down for the second image
        combined.paste(im,(0,y_offset))
        y_offset+=im.height
    combined.save(out_path)
    return True
        


MS_QUESTION_START= re.compile(r"^\s*(\d{1,2})\s+", re.MULTILINE)
MS_IMAGE_DIR="static/ms_images"
def process_mark_scheme(pdf_path,meta):
    #creats dir for ms images
    os.makedirs(MS_IMAGE_DIR,exist_ok=True)
    
    doc=pymupdf.open(pdf_path)
    source_file=os.path.basename(pdf_path)
    chunks=[]
    #non exisiting qnums are skipped
    for q_num in range(1,41):
        region=find_question_rows(doc,q_num)
        if region is None:
            continue
        start_page,start_y,end_page,end_y=region
        chunk_id = make_chunk_id(meta["paper_code"], source_file, q_num)
        image_name = f"ms_{meta['year']}_Q{q_num}_{chunk_id}.png"
        image_path = os.path.join(MS_IMAGE_DIR, image_name)

        if not os.path.exists(image_path):
            ok = render_region(doc, start_page, start_y, end_page, end_y, image_path)
            if not ok:
                continue

        chunk_meta = dict(meta)
        chunk_meta["question_number"] = q_num
        chunk_meta["chunk_id"] = chunk_id
        chunk_meta["image_path"] = f"/static/ms_images/{image_name}"

        # Minimal placeholder text - never displayed, never embedded for search
        chunks.append(Document(
            page_content=f"Mark scheme for June {meta['year']} Question {q_num}",
            metadata=chunk_meta,
        ))

    doc.close()
    print(f"  {source_file}: {len(chunks)} mark scheme images")
    return chunks



    # #loops thru every question, enumerate gives is an index i to track num of iters
    # for i, match in enumerate(matches):
    #     q_num=int(match.group(1))
    #     # checks the number climbs by exactly 1 each time - catches stray
    #     # numbers inside working, which aren't real question starts
    #     if chunks and q_num != chunks[-1].metadata["question_number"] + 1:
    #         continue
    #     start=match.start() #character where current q begins
    #     # to get the end of a question we look at when the next question starts
    #     # if its the last question then we copy everything till that point
    #     end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)

    #     text=full_text[start:end].strip()
    #     if not text:
    #         continue
    #     #fresh copy of metadata 
    #     chunk_meta=dict(meta)
    #     chunk_meta["question_number"]=q_num
    #     chunk_meta["chunk_id"] = make_chunk_id(
    #         meta["paper_code"], os.path.basename(pdf_path), q_num
    #     )
        
    #     chunks.append(Document(page_content=text,metadata=chunk_meta))

    # return chunks

#only uploads brand new items in the database, loops thru all extracted chunks and if it already exists its discarded
#process 50 chunks at a time and no repeats
#allows gemini to make embeddings easily for a new file since it doesnt recompute for all files
def ingest_folder(folder="./papers",persist_directory="./chroma_db"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)

    existing_ids = set(vector_store.get()["ids"])
    print(f"Store already contains {len(existing_ids)} chunks")

    all_new = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".pdf"):
            continue
        meta=parse_filename(filename)
        if meta is None:
            print(f"SKIP (filename didn't match pattern): {filename}")
            continue
        path =os.path.join(folder,filename)

        if meta["doc_type"]=="mark_scheme":
            chunks=process_mark_scheme(path,meta)
        else:
            chunks=process_edexcel_pdf(
                path, meta["year"], meta["paper_code"], meta["doc_type"]
            )

        #if a chunks ID alr exists in database its discarded
        fresh=[c for c in chunks if c.metadata["chunk_id"] not in existing_ids]
        print(f"{filename}: {len(chunks)} parsed, {len(fresh)} new")
        all_new.extend(fresh)

    if not all_new:
        print("Nothing new to add.")
        return vector_store

    
    start_index = 0
    requests_this_minute=0
    minute_start=time.time()
    total_chunks = len(all_new)

    while start_index < total_chunks:
        end_index = start_index + BATCH_SIZE
        current_batch = all_new[start_index:end_index]

        batch_ids = [c.metadata["chunk_id"] for c in current_batch]

        # If sending this batch would push us over the safe per-minute
        # ceiling then wait out whats left of the current minute first
        if requests_this_minute + len(current_batch) > EMBED_RPM_LIMIT - SAFETY_MARGIN:
            elapsed = time.time() - minute_start
            wait = max(0, 60 - elapsed) + 2   # +2s buffer past the boundary
            print(f"  approaching rate limit ({requests_this_minute} used) - "
                  f"pausing {wait:.0f}s")
            time.sleep(wait)
            requests_this_minute = 0
            minute_start = time.time()

        try:
            vector_store.add_documents(documents=current_batch, ids=batch_ids)
        except Exception as e:
            #catch the error
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                print(f"  hit 429 mid-batch, backing off 65s: {e}")
                time.sleep(65)
                requests_this_minute = 0
                minute_start = time.time()
                continue   # retry this exact batch, don't advance start_index
            raise

        requests_this_minute += len(current_batch)
        print(f"Uploaded chunks {start_index} to {min(end_index, total_chunks)} / {total_chunks}")
        start_index += BATCH_SIZE
    return vector_store

        
#get answer for corresponding question as an image
def get_mark_scheme_for(vector_store,year,question_number):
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
    if not results["metadatas"]:
        return None
    return results["metadatas"][0].get("image_path") or None

#EVALUATION
def generate_eval_set(vector_store, output_path="eval_set.json", limit=40):
    llm=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)
    llm= llm | StrOutputParser()
    stored=vector_store.get(where={"doc_type":"question_paper"})
    eval_items=[]
    for doc_text,meta in zip(stored["documents"][:limit],stored["metadatas"][:limit]):
        prompt=f"""A maths teacher is searching a database of past exam questions.
        Write ONE short, natural search query (5-10 words) they might type to find
        this specific question. Describe the TOPIC and SKILL, not the exact numbers.
        Return only the query, nothing else.
        QUESTION:
        {doc_text[:800]}"""

        response=llm.invoke(prompt)
        query=response.strip()
        eval_items.append({"query":query,"expected":[meta["chunk_id"]],"source":"synthetic"})
        print(f"Q{meta['question_number']}: {query}")
        time.sleep(1)   
    with open(output_path,"w") as f:
        json.dump(eval_items,f,indent=2)
    print(f"\nWrote {len(eval_items)} eval items to {output_path}")
    return eval_items

#retrieve fn is a search function so we can implement any type of search we want
def evaluate(retrieve_fn, eval_path="eval_set.json", k_values=(1, 3, 5, 10),label=""):
    with open(eval_path) as f:
        eval_items=json.load(f)
    max_k=max(k_values)
    hits={k:0 for k in k_values}
    reciprocal_ranks=[]
    failures=[]

    for item in eval_items:
        query=item["query"]
        expected=set(item["expected"])
        results=retrieve_fn(query,k=max_k)
        time.sleep(0.75)
        retrieved_ids=[d.metadata["chunk_id"] for d in results]

        for k in k_values:
            if expected & set(retrieved_ids[:k]):
                hits[k]+=1

        rr=0.0
        for position, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in expected:
                rr=1.0/position
                break
        reciprocal_ranks.append(rr)
        if rr==0.0:
            failures.append(query)

    total = len(eval_items)

    print("\n" + "=" * 50)
    print(f"RESULTS  ({total} queries)")
    print("=" * 50)
    for k in k_values:
        print(f"  recall@{k:<3} {hits[k] / total:.3f}   ({hits[k]}/{total})")
    print(f"  MRR      {sum(reciprocal_ranks) / total:.3f}")

    if failures:
        print(f"\nComplete misses ({len(failures)}):")
        for q in failures[:10]:
            print(f"  - {q}")

    return {
        "label": label,
        "recall": {k: hits[k] / total for k in k_values},
        "mrr": sum(reciprocal_ranks) / total,
        "failures": failures,
    }

#recall@k asks "did we find the ONE chunk this query was generated from"
#but our queries are topical, so 8 questions can be correct and the metric
#only counts 1. precision@k asks the fairer question: of what we returned,
#how much is actually on topic. we reuse the agentic grader as the judge.
def evaluate_precision(retrieve_fn, eval_path="eval_set.json", k=5, label=""):
    from src.rag_project.agentic import grade_documents_batched

    with open(eval_path) as f:
        eval_items = json.load(f)

    scores = []
    for item in eval_items:
        query = item["query"]
        docs = retrieve_fn(query, k=k)
        if not docs:
            scores.append(0.0)
            continue
        _, score = grade_documents_batched(query, docs[:k])
        scores.append(score)
        time.sleep(1)          # grader is an API call, stay under the RPM cap

    mean = sum(scores) / len(scores)
    print(f"\n{label}: precision@{k} = {mean:.3f}  ({len(scores)} queries)")
    return {"label": label, f"precision@{k}": mean}



#HYBRID SEARCH

#load all documents since BM25 needs raw text and not vectors so we must get all the text and metadata
def load_all_documents(vector_store):
    stored=vector_store.get()
    docs=[]
    for text,meta in zip(stored["documents"],stored["metadatas"]):
        docs.append(Document(page_content=text,metadata=meta))
    return docs

#takes the Document objects, creates a keyword frequencey index in RAM
def build_hybrid_retriever(vector_store,k=10):
    all_docs=load_all_documents(vector_store)
    #creates keyword-frequency index in RAM
    bm25=BM25Retriever.from_documents(all_docs)
    bm25.k=k
    #Dense is out chroma DB retrieval
    #it uses cosinse distance or others to find docs similar to query
    dense=vector_store.as_retriever(search_kwargs={"k":k})
    #Ensembled retivere combines both BM25 and this
    #BM25 uses terms and doc frequencies so its sparse
    #ChromaDB os demse 
    #final results is caluclated by sclainf these two values and getting RRF score (reciprocal rank fusion)
    #BM25 given 0.4 weight and ChromaDB 0.6
    return EnsembleRetriever(
        retrievers=[bm25,dense],
        weights=[0.4,0.6],
    )

#if user puts a year or marks in query, it isnt treated as math but database filter
YEAR_IN_QUERY = re.compile(r"\b(20\d{2})\b")
MARKS_IN_QUERY = re.compile(r"(\d+)\s*marks?\b", re.IGNORECASE)

#if a year or marks is found in query we save that in filters
#and delete it fromed the clean query so vector search doesnt get confused by it
def extract_filters(query):
    filters={}
    cleaned=query
    year_match=YEAR_IN_QUERY.search(query)
    if year_match:
        filters["year"]=year_match.group(1)
        cleaned=cleaned.replace(year_match.group(0), "")

    marks_match=MARKS_IN_QUERY.search(query)
    if marks_match:
        filters["marks"]=int(marks_match.group(1))
        cleaned=cleaned.replace(marks_match.group(0), "")
    return cleaned.strip(), filters

#filters those that dont meet the filter requirements
def filtered_retrieve(vector_store,query,k=10):
    #get the query without marks and year in it
    cleaned_query,filters= extract_filters(query)
    #marks and year added into conditions list
    conditions=[{"doc_type": "question_paper"}]
    for key,value in filters.items():
        conditions.append({key: value})
    where={"$and": conditions} if len(conditions)>1 else conditions[0]
    #perform ChromaDB search using the requirments in where, alongside cleaned query
    return vector_store.similarity_search(cleaned_query, k=k, filter=where)

#CROSS ENCODER RE-RANKING

#Cross encoder is a local AI model trained to score how well a document answer a query
reranker=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query,docs,top_k=10):
    if not docs:
        return []
    
    #the cross encoder needs a list of pairs [Query,Doc 1] , [Query, Doc 2]
    pairs=[[query,doc.page_content] for doc in docs]
    #compute the scores, store them with corresponding doc and return top K docs based on score
    scores=reranker.predict(pairs)
    scored = sorted(zip(docs,scores),key=lambda x: x[1], reverse=True)
    return [doc for doc, score in scored[:top_k]]

#this function combines all of these and returns the ranking
def full_retrieve(vector_store,hybrid_retriever,query,k=10,fetch_k=30):
    cleaned_query,filters=extract_filters(query)
    candidates= hybrid_retriever.invoke(cleaned_query)[:fetch_k]
    candidates = [d for d in candidates if d.metadata.get("doc_type") == "question_paper"]
    #Ensemble retriver is the function that combines BM25 and
    #It doesnt support ChromaDB filters so we get top 30 queries manuallt\y that match the metadata
    #and then we chop it down to top 10
    if filters:
        candidates = [
            d for d in candidates
            if all(d.metadata.get(key) == value for key, value in filters.items())
        ]
    return rerank(cleaned_query, candidates, top_k=k)

#GENERATION
#adding AI to create a chat like conversation 

ANSWER_PROMPT = """You are helping a maths teacher search a database of Edexcel IGCSE past paper questions.
Answer the teacher's request using ONLY the exam questions provided below.
RULES:
- Cite every question you mention as [June YEAR, Q NUMBER].
- If the provided questions do not match the request, say so plainly:
  "I couldn't find questions matching that in the papers I have."  Do NOT invent questions or adapt unrelated ones.
- If only some are relevant, use those and ignore the rest.
- Be concise. The teacher wants to know WHICH questions exist and why they match.
RETRIEVED QUESTIONS:
{context}
TEACHER'S REQUEST: {question}
ANSWER:"""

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

def answer_question(vector_store,hybrid_retriever,query,k=5):
    #if we found no questions then we return this string 

    docs= full_retrieve(vector_store,hybrid_retriever,query,k=k)
    if not docs:
        return {
            "answer": "I couldn't find questions matching that in the papers I have.",
            "sources": [],
        }
    #temperature 0 meand no creativity only factual and mathematical
    llm=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0) | StrOutputParser()
    prompt=ANSWER_PROMPT.format(context=format_context(docs),question=query)
    response_text = llm.invoke(prompt)

    return {
        "answer": response_text,
        "sources": [
            {
                "year": d.metadata["year"],
                "question_number": d.metadata["question_number"],
                "marks": d.metadata["marks"],
                "page": d.metadata["page_number"],
                "chunk_id": d.metadata["chunk_id"],
            }
            for d in docs
        ],
        }
#adding mark scheme to the response that the LLM wud give
#weve already done the mapping from qp to ms so we use that here
def answer_with_mark_scheme(vector_store,hybrid_retriever,query,k=3):
    result=answer_question(vector_store,hybrid_retriever,query,k=k)
    docs=full_retrieve(vector_store,hybrid_retriever,query,k=k)

    for source,doc in zip(result["sources"], docs):
        ms_text=get_mark_scheme_for(vector_store,doc.metadata["year"], doc.metadata["question_number"])
        source["mark_scheme"]=ms_text[:500] if ms_text else None
    
    return result
    


if __name__ == "__main__":
    vector_store = ingest_folder()

    if not os.path.exists("eval_set.json"):
        generate_eval_set(vector_store)
    else:
        print("eval_set.json already exists - skipping regeneration "
              "(delete it if you want to rebuild the eval set)")

    # Build once, reuse for both places that need it below - this is the
    # slow step (rebuilds the BM25 index over every chunk), so it only
    # runs a single time now instead of twice.
    print("Building hybrid retriever...")
    hybrid = build_hybrid_retriever(vector_store, k=10)

    # Wrapper to make the agent's output readable by the evaluate() function
    def agentic_eval_wrapper(query, k):
        # Run your Corrective RAG loop
        result = agentic_search(vector_store, hybrid, query, k=k)
        
        # evaluate() expects objects with a metadata dictionary. 
        # We create a quick dummy class to hold the chunk_ids for the test.
        class DummyDoc:
            def __init__(self, chunk_id):
                self.metadata = {"chunk_id": chunk_id}
                
        return [DummyDoc(source["chunk_id"]) for source in result["sources"]]

    # precision judging needs the real text and not just chunk_ids
    def agentic_docs_wrapper(query, k):
        result = agentic_search(vector_store, hybrid, query, k=k)
        ids = [s["chunk_id"] for s in result["sources"]]
        if not ids:
            return []
        stored = vector_store.get(where={"chunk_id": {"$in": ids}})
        return [Document(page_content=t, metadata=m)
                for t, m in zip(stored["documents"], stored["metadatas"])]


    
    # Run the evaluations
    print("\nRunning evaluations... (This may take a few minutes due to AI grading)")
    results = [
        evaluate(lambda q, k: vector_store.similarity_search(q, k=k),
                 label="1. baseline (dense)"),
        evaluate(lambda q, k: hybrid.invoke(q)[:k],
                 label="2. + hybrid BM25"),
        evaluate(lambda q, k: filtered_retrieve(vector_store, q, k),
                 label="3. + metadata filter"),
        evaluate(lambda q, k: rerank(q, vector_store.similarity_search(q, k=30), top_k=k),
                 label="4. + rerank"),
        evaluate(lambda q, k: full_retrieve(vector_store, hybrid, q, k, fetch_k=30),
                 label="5. full stack"),
        evaluate(agentic_eval_wrapper, 
                 label="6. + agentic CRAG"),
    ]

    # Save the accuracy numbers to your hard drive
    with open("results_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to results_comparison.json!")

    # Print the final comparison table!
    print("\n\nSUMMARY TABLE")
    print(f"{'Strategy':<28} {'Recall@1':>8} {'Recall@5':>8} {'MRR':>8}")
    print("-" * 55)
    for r in results:
        # Some values might be stored as strings if they are dict keys, so we format them carefully
        r1 = r['recall'].get(1, r['recall'].get('1', 0.0))
        r5 = r['recall'].get(5, r['recall'].get('5', 0.0))
        print(f"{r['label']:<28} {r1:>8.3f} {r5:>8.3f} {r['mrr']:>8.3f}")

        print("\n\nPRECISION (LLM judge)")
    print("=" * 55)
    precision_results = [
        evaluate_precision(lambda q, k: vector_store.similarity_search(q, k=k),
                           label="1. baseline (dense)"),
        evaluate_precision(lambda q, k: full_retrieve(vector_store, hybrid, q, k, fetch_k=30),
                           label="5. full stack"),
        evaluate_precision(agentic_docs_wrapper,
                           label="6. + agentic CRAG"),
    ]
    with open("precision_comparison.json", "w") as f:
        json.dump(precision_results, f, indent=2)


    # ==========================================
    # NEW PHASE 6 ADDITION: Test Generation & Refusal
    # ==========================================
    print("\n\n" + "="*60)
    print("PHASE 6: GENERATION & REFUSAL TESTS")
    print("="*60)

    test_queries = [
        "questions about circle theorems",           # Valid: should work
        "5 mark questions on standard form",         # Valid: metadata + semantic
        "questions about quantum entanglement",      # Invalid: SHOULD REFUSE
        "recipes for chocolate cake",                # Invalid: SHOULD REFUSE
    ]

    for q in test_queries:
        print("\n" + "-" * 60)
        print(f"USER QUERY: {q}")
        print("-" * 60)
        
        result = agentic_search(vector_store, hybrid, q)
        print(f"Refused: {result['refused']}")
        print(f"Reason: {result['reason']}")
        print(f"Sources used: {len(result['sources'])}")
        
        print("AI ANSWER:")
        print(result["answer"])
        print(f"\nSources used: {len(result['sources'])}")
        
        # Quick check to prove the mark scheme is attached to the payload
        if result["sources"] and "mark_scheme_image" in result["sources"][0]:
            print("Status: Mark scheme successfully attached to sources!")
    




