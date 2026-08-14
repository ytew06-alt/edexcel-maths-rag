# import pymupdf #PyMuPDF that can extract text and images from PDFs
# import os
# from langchain_core.documents import Document #document is LangChain data container, holding text and metadata of the text
# from langchain_text_splitters import RecursiveCharacterTextSplitter #splits text smartly to not cut out sentences
# from langchain_chroma import Chroma #our vector database stored locally on the harddrive
# from langchain_google_genai import GoogleGenerativeAIEmbeddings #numbers that represent the documents/chunks
# from config import GEMINI_API_KEY
# import shutil
# import re

# os.environ['GOOGLE_API_KEY'] = GEMINI_API_KEY


# NOISE_PATTERNS=[
#     r"DO NOT WRITE IN THIS AREA",
#     r"\*P\d+A\d+\*", #barcodes
#     r"PhysicsAndMathsTutor\.com",
#     r"\bPMT\b",
#     r"\bTurn over\b",

# ]

# def clean_text(text):
#     for pattern in NOISE_PATTERNS:
#         text=re.sub(pattern,"",text) #re looks for junk text and replaces it with ""
#     text=re.sub(r"\n\s*\n\s*\n+", "\n\n", text) #replaces much bigger empty spaces into double spaces
#     return text

# #this exact line indicates the end of questions, and we take the question numbers and marks store them as metadata
# QUESTION_END = re.compile(r"\(Total for Question (\d+) is (\d+) marks?\)")
# #process the entire pdf together so if half of question 14 is on page 5 and half on page 6 that doesnt effect anything
# def process_edexcel_pdf(pdf_path, year, paper_code, doc_type):
#     doc=pymupdf.open(pdf_path)
#     full_text=""
#     page_starts=[]
#     #
#     for page_num in range(len(doc)):
#         text=clean_text(doc[page_num].get_text("text"))
#         #need page starts since turning everything into one massive strings we still need to save metadata
#         #the list is like [(0, 1), (2500, 2), (5200, 3), (8100, 4)] page 1 starts at 2500 chars page 3 starts at 5200 etc
#         page_starts.append((len(full_text),page_num + 1))
#         full_text+=text+"\n"
#     doc.close()

# #given a character number find out which page its on
#     def page_for_position(pos):
#         page=1
#         for start,num in page_starts:
#             if start<=pos:
#                 page=num
#             else:
#                 break
#         return page
#     chunks=[]
#     cursor=0 #where previous question ended

#     #scans entire text string and scans for "Total for Question 2 is 13" statements indicating end of each question
#     for match in QUESTION_END.finditer(full_text):
#         q_num=int(match.group(1))
#         marks=int(match.group(2))

#         #splits the full text into a question based on start and end chars
#         question_text=full_text[cursor:match.end()]
#         #cursor tells us where last question ended
#         start_pos=cursor
#         cursor=match.end()

#         #this section cuts out any general instructions that are between questions
#         #like write your answers in the space provided

#         #find the actual start of the question ignoring junk
#         start_marker=re.compile(rf"^\s*{q_num}\s+", re.MULTILINE)
#         found=start_marker.search(question_text)
#         if found:
#             question_text=question_text[found.start():]

#         question_text=question_text.strip()
#         if not question_text:
#             continue

#         #packages each question text into a LangChain Document and stores in chunks with metadata
#         chunks.append(Document(
#             page_content=question_text,
#             metadata={
#                 "source_file": os.path.basename(pdf_path),
#                 "page_number": page_for_position(start_pos, page_starts), # Passing the map here
#                 "year": year,
#                 "paper_code": paper_code,
#                 "doc_type": doc_type,
#                 "question_number": q_num,
#                 "marks": marks,
#             }
#         ))

#         return chunks




# def create_vector_db(chunks,persist_directory="./chroma_db"):
#     if os.path.exists(persist_directory):
#         print(f"Clearing old database at {persist_directory}")
#         shutil.rmtree(persist_directory)
#     #for every chunk it makes an API call and return a list of numbers to denote mathematical meaning of the text
#     embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
#     #creates the vector db
#     vector_store=Chroma.from_documents(
#         documents=chunks,
#         embedding=embeddings
#         ,persist_directory=persist_directory
#     )
#     print("Vector Database created and saved")
#     return vector_store

# #testing the above functions
# test_file_path= "./4MA1_1H_June_2023.pdf"
# if os.path.exists(test_file_path):
#     document_chunks=process_edexcel_pdf(
#         pdf_path=test_file_path,
#         year="2023",
#         paper_code="1H",
#         doc_type="question_paper"
#     )
#     db=create_vector_db(document_chunks)
# else:
#     print("File not found!")


import pymupdf #PyMuPDF that can extract text and images from PDFs
import os
from langchain_core.documents import Document #document is LangChain data container, holding text and metadata of the text
from langchain_text_splitters import RecursiveCharacterTextSplitter #splits text smartly to not cut out sentences
from langchain_chroma import Chroma #our vector database stored locally on the harddrive
from langchain_google_genai import GoogleGenerativeAIEmbeddings #numbers that represent the documents/chunks
from config import GEMINI_API_KEY
import shutil
import re

os.environ['GOOGLE_API_KEY'] = GEMINI_API_KEY


NOISE_PATTERNS=[
    r"DO NOT WRITE IN THIS AREA",
    r"\*P\d+A\d+\*", #barcodes
    r"PhysicsAndMathsTutor\.com",
    r"\bPMT\b",
    r"\bTurn over\b",

]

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

        #packages each question text into a LangChain Document and stores in chunks with metadata
        chunks.append(Document(
            page_content=question_text,
            metadata={
                "source_file": os.path.basename(pdf_path),
                "page_number": page_for_position(start_pos, page_starts), # Passing the map here
                "year": year,
                "paper_code": paper_code,
                "doc_type": doc_type,
                "question_number": q_num,
                "marks": marks,
            }
        ))

    return chunks




def create_vector_db(chunks,persist_directory="./chroma_db"):
    if os.path.exists(persist_directory):
        print(f"Clearing old database at {persist_directory}")
        shutil.rmtree(persist_directory)
    #for every chunk it makes an API call and return a list of numbers to denote mathematical meaning of the text
    embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    #creates the vector db
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
        ,persist_directory=persist_directory
    )
    print("Vector Database created and saved")
    return vector_store

#testing the above functions
test_file_path= "./4MA1_1H_June_2023.pdf"
if os.path.exists(test_file_path):
    document_chunks=process_edexcel_pdf(
        pdf_path=test_file_path,
        year="2023",
        paper_code="1H",
        doc_type="question_paper"
    )
    db=create_vector_db(document_chunks)
else:
    print("File not found!")