# Conversational product discovery

Search a local product catalog in Streamlit. A FastAPI backend combines keyword matches with embedding similarity and retrieves product details from SQLite.

## Problem

Shoppers often describe needs in natural language. A credible demo should show **query → retrieval → ranked results → optional personalization**, with transparent data and evaluation hooks.

## Solution

- **Semantic search**: query embedding compared to **precomputed per-product embeddings** (cosine similarity in-process; no external vector database).
- **Conversation**: local templates combine intent and entity cues with hybrid search.
- **Recommendations**: item/user collaborative signals, NMF-style factors, content heuristics, and a **popularity baseline**—with **offline overlap/sanity metrics** exposed from the API.

## Architecture

```mermaid
flowchart LR
  U[User] --> S[Streamlit UI]
  S --> A[FastAPI API]
  A --> E[Embedding model]
  A --> R[Recommendation engine]
  A --> D[(SQLite)]
  E --> D
  R --> D
```

## System flow

1. User sends a message in Streamlit → `POST /api/conversation`.
2. Backend reads topics and price limits such as "under $1,200" or "around $50". It runs **semantic search** over stored embeddings within those limits, and **fills with keyword search** if needed. Topics narrow the search only to categories that the catalog uses.
3. Chat uses local templates. When no products match, it can show fictional examples marked with `generated: true`. These examples never enter the catalog.
4. **Recommendations**: `POST /api/recommendations` with `hybrid`, `content_based`, or `popular`.
5. **Metrics**: `GET /api/metrics/evaluation` returns embedding statistics (when enough embedded products exist), Jaccard overlap between hybrid vs content lists, and simple list checks.

## Data (explicit)

| Source | Role |
|--------|------|
| [FakeStore API](https://fakestoreapi.com/) | Small public JSON sample (~20 items). |
| [DummyJSON](https://dummyjson.com/) | Up to 100 sample products. |
| **Synthetic** | Templated titles/descriptions/prices to reach a configurable target size. Placeholder images via `picsum.photos` (not merchant photography). |

**Default catalog size** is **2,500** rows (`CATALOG_TARGET` env var, clamped 50–50,000). This is **not** “millions of real SKUs”; it is a **controlled demo corpus**.

Ingestion replaces existing `products` and dependent interaction/review/recommendation rows (see `scripts/fetch_real_products.py`).

## Metrics

`GET /api/metrics/evaluation` (see `backend/evaluation/metrics.py`):

- **Embedding stats** (only if ≥ 2 embedded products): mean/std of cosine similarities on a small sample; duplicate encoding of a fixed probe for determinism.
- **Recommendation overlap**: Jaccard between top‑k `hybrid` vs `content_based` for a fixed demo user (cold-start aware).
- **Ranking sanity**: counts, duplicate IDs, finite scores.

These are **sanity checks**, not substitutes for production measurement (A/B tests, replay, latency SLOs).

## Setup

**Requirements:** Python 3.10+, ~2GB disk for PyTorch/sentence-transformers on first run.

```bash
pip install -r requirements.txt
python scripts/setup_database.py --yes
python scripts/fetch_real_products.py
```

**Terminal 1 — API**

```bash
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — UI**

```bash
streamlit run frontend/app.py
```

Optional: `API_URL=http://127.0.0.1:8000` if the UI runs elsewhere.

## Tests

```bash
pytest tests/ -q
```

Uses `httpx` + `TestClient`; database URL is overridden in `tests/conftest.py`. Tests avoid importing PyTorch so they can run in minimal CI; after `fetch_real_products.py`, manually exercise `POST /api/conversation` via `/docs` or Streamlit when embeddings are available.

## API (core)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness |
| POST | `/api/conversation` | Chat + product hits |
| POST | `/api/search` | Semantic search only |
| POST | `/api/recommendations` | `hybrid` · `popular` · `content_based` · `collaborative` · `user_based` · `matrix_factorization` |
| POST | `/api/interactions` | The read-only demo returns 403. Use the local operator command below. |
| GET | `/api/metrics/evaluation` | Offline metrics JSON |

OpenAPI is at `/docs`.

## Local interaction imports

Only an operator with local SQLite access can add training data. Use an existing user ID and catalog product ID. New databases created by the setup script include the Streamlit profile `demo_user_123`.

    python -m scripts.record_interaction USER_ID PRODUCT_ID view --duration-seconds 30

Restart the API after importing events to refresh the collaborative model. The API builds a sparse snapshot once per worker at startup. Without trusted events it recommends popular products. Personalized lists leave out products the user already has events for, so a list can be shorter than requested or empty. Collaborative scores are relative to that user's best match in the same list.

Each user, product and event type has one record. Imports retain 90 days of operator events and cap the set at 4,096 records, 128 per user, 256 users and 1,024 products. Prior HTTP submissions stay in the database and are excluded from training.

## Limitations

- **Local / single-node** SQLite; not horizontally scaled.
- **No** real computer-vision search (previous image-upload path removed as misleading).
- Chat stays local. Each worker allows 12 conversation requests per minute per client address, 60 per minute overall, and two concurrent local searches. A 15-second response deadline applies. Use a trusted proxy with shared limits for network deployments.
- Recommendations are **toy algorithms** on sparse demo interactions; hybrid scores are **not** production-grade rankers.
- Catalog is **mixed public samples + synthetic** data; do not present it as proprietary or “live” inventory.

## License

See `LICENSE`.
