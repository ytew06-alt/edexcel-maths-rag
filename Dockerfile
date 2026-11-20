FROM python:3.12-slim

RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install dependencies first for docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# pre-download cross-encoder model at build time
RUN python -c "from sentence_transformers import CrossEncoder; \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "src.rag_project.main:app", "--host", "0.0.0.0", "--port", "8000"]
