# AML-System-Deploy

Production inference API for **VigilNet** — real-time Anti-Money Laundering (AML) detection.

This repository contains **only** the online inference pipeline. Training, evaluation, and offline preprocessing code have been intentionally excluded.

---

## Architecture

```
POST /predict  ──►  OnlineAMLSystem
POST /api/analyze      │
GET  /health           ├─► BehaviourEncoder  (transformer_encoder.pth)
GET  /docs             ├─► GATv2Model        (gatv2_model.pth)       → graph_embeddings.pt lookup
                       ├─► FusionNetwork     (fusion_network.pth)
                       ├─► MemoryProjection  + FeatureFusion
                       ├─► TransactionProcessor  (transaction_sequences.pkl)
                       ├─► GraphUpdater          (weighted_graph.pkl)
                       └─► RiskMemoryUpdater     (risk_memory.pkl, pagerank_scores.pkl, community_features.pkl)
```

---

## Directory Structure

```
AML-System-Deploy/
├── behaviour/          # BehaviourEncoder model + dataset vocab helpers
├── fusion/             # FusionNetwork classifier
├── gnn/                # GATv2Model architecture
├── graph/              # Edge weight, PageRank, Community, Risk Memory helpers
├── online/             # FastAPI app + runtime updaters
├── representation/     # MemoryProjection + FeatureFusion modules
├── models/             # Trained weights (behaviour_encoder.pth, gatv2_model.pth, fusion_network.pth)
├── data/
│   └── processed/      # ← POPULATE BEFORE STARTING (see below)
├── requirements.txt
├── Dockerfile
├── render.yaml         # Render Blueprint configuration
├── runtime.txt         # Runtime version information
└── .gitignore
```

---

## Processed Data Requirements

The following files must be present in `data/processed/` before starting the server.  
They are **not included** in this repository and must be deployed separately (e.g. mounted via Render Persistent Disk or local volume).

| File | Size | Description |
|------|------|-------------|
| `transaction_sequences.pkl` | ~433 MB | Per-account transaction history |
| `weighted_graph.pkl` | ~88 MB | Pre-built NetworkX transaction graph |
| `graph_embeddings.pt` | ~251 MB | Pre-computed GATv2 node embeddings |
| `behaviour_embeddings.pkl` | ~277 MB | Pre-computed BehaviourEncoder embeddings |
| `risk_memory.pkl` | ~40 MB | Account risk memory |
| `pagerank_scores.pkl` | ~13 MB | Personalized PageRank scores |
| `community_features.pkl` | ~30 MB | Louvain community statistics |
| `node_risk_scores.pkl` | ~13 MB | Initial node risk scores |

---

## Quickstart (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ensure data/processed/ is populated (see above)

# 3. Start the server
uvicorn online.api:app --host 0.0.0.0 --port 8005

# 4. Verify health
curl http://localhost:8005/health

# 5. Browse API docs
open http://localhost:8005/docs
```

---

## Docker

```bash
# Build
docker build -t vigilnet-aml:latest .

# Run — mount your processed data directory
docker run -p 8005:8005 \
  -v /absolute/path/to/data/processed:/app/data/processed \
  vigilnet-aml:latest
```

---

## Render Deployment

This repository is optimized for deployment on [Render](https://render.com) using the provided `render.yaml` Blueprint.

### Prerequisites for Render
1. A Render account.
2. A Git repository (e.g., GitHub, GitLab) containing this code.
3. Processed data files uploaded to an external storage (S3, Google Drive, etc.) so they can be pulled onto the Render Persistent Disk.

### Deployment Steps
1. In the Render Dashboard, click **New** -> **Blueprint**.
2. Select your repository.
3. Render will parse `render.yaml` and create a Web Service with a 10 GB Persistent Disk mounted at `/app/data/processed`.
4. Once the service is created, SSH into the service (or use a temporary start command script) to download the processed data files into the mount directory `/app/data/processed`.
5. Restart the service. The service will load the models and data files, and then report a `healthy` status via the `/health` endpoint.

---

## API Endpoints

### `POST /predict`
Raw inference endpoint. Accepts full transaction payload, returns per-account probabilities.

### `POST /api/analyze`
Frontend-oriented endpoint. Maps mock UI account IDs to dataset accounts, returns case-oriented response with risk level and case ID.

### `GET /health`
Returns `{"status": "healthy"}` when the system is fully initialized.

### `GET /docs`
Swagger UI — auto-generated from FastAPI.
