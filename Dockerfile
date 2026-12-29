# Phase 2: Dockerfile for PakBuild AI-Driven Cement & Steel E-commerce Platform
FROM python:3.11-slim

# Runtime environment settings (no secrets or API keys stored in image)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_APP=app:app \
    HF_HOME=/app/.cache/huggingface

# Set container working directory
WORKDIR /app

# Install minimal system runtime dependencies over HTTPS (libgomp1 for FAISS/PyTorch CPU, curl for health checks)
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list.d/* && \
    apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency list first to leverage Docker layer caching
COPY requirements.txt .

# Install CPU-only PyTorch first to avoid downloading multi-GB CUDA packages on Linux,
# then install all dependencies from requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Pre-cache open-source Hugging Face models used by RAG and the LoRA adapter
# so the container runs offline and starts quickly without re-downloading models
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" && \
    python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M-Instruct'); AutoModelForCausalLM.from_pretrained('HuggingFaceTB/SmolLM2-135M-Instruct')"

# Copy the PakBuild application files into /app (filtered by .dockerignore in Phase 3)
COPY . .

# Ensure database and vector_store directories exist
RUN mkdir -p /app/database /app/database/vector_store

# Expose Flask application port
EXPOSE 5000

# Start the Flask application bound to all interfaces on port 5000 (without debug reloader)
CMD ["python", "-m", "flask", "--app", "app:app", "run", "--host=0.0.0.0", "--port=5000"]
