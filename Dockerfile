#base OS
#this installs the linux image, whihc is the source image
#and it alreayd has python 3.12 installed, slim means its a smaller version with no extra tools installed

FROM python:3.12-slim

# Force Linux to install the latest security patches
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

#all the commands below correspond to this dir inside the docker containter
#this directory is not in our computer its inside docker
WORKDIR /app


# Copy just this one file in first, before the rest of the code.
# Docker caches each layer. If only your Python files change later,
# Docker skips reinstalling packages and reuses this cached layer - much
# faster rebuilds. If we copied everything at once, ANY file change would
# force a full reinstall every time.
COPY requirements.txt .

# Install everything listed requirmenets
# --no-cache-dir: don't keep pip's download cache - it's dead weight in
# the final image and does nothing useful once install is done.
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the cross-encoder at BUILD time, so the first request
# doesn't wait on a 90MB HuggingFace download.
RUN python -c "from sentence_transformers import CrossEncoder; \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

#now copy everything else like source code files and data
COPY . .

#container listens to this port  for requests
EXPOSE 8000

# The command that runs when the container starts.
# 0.0.0.0 means "accept connections from outside the container" -
# 127.0.0.1 would only accept connections from inside itself, useless here.
CMD ["uvicorn", "src.rag_project.main:app", "--host", "0.0.0.0", "--port", "8000"]