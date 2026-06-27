FROM python:3.11-slim

# System dependencies for networkx + torch-geometric
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY behaviour/   ./behaviour/
COPY fusion/      ./fusion/
COPY gnn/         ./gnn/
COPY graph/       ./graph/
COPY online/      ./online/
COPY representation/ ./representation/
COPY models/      ./models/

# Processed data is expected to be mounted at /app/data/processed
# at container runtime. Example:
#   docker run -v /path/to/processed:/app/data/processed ...
RUN mkdir -p data/processed

EXPOSE 8005

CMD ["uvicorn", "online.api:app", "--host", "0.0.0.0", "--port", "8005"]
