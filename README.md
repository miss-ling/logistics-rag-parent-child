# Logistics RAG Knowledge Base

A full-stack Chinese logistics customer-service RAG application. It ingests PDF
knowledge bases, builds parent-child chunks, combines dense and BM25 retrieval,
reranks evidence, streams grounded answers, and displays page-level citations in
a React interface.

## Highlights

- Parent-child chunking with semantic parent groups and overlapping child chunks.
- Child-level dense and BM25 retrieval with parent-level context restoration.
- Reciprocal Rank Fusion (RRF) for combining ranked retrieval branches.
- Query rewriting and Chinese lexical reranking.
- PDF text extraction with a PyMuPDF fallback for MarkItDown failures.
- PyMuPDF table-region extraction with Pandas cleaning and quality checks.
- Optional table and visual-page extraction metadata.
- Streaming answers through Server-Sent Events.
- Source citations with PDF page previews.
- RAGAS and Recall@5 evaluation scripts.
- SQLite, PostgreSQL, and MySQL support through SQLAlchemy.
- Milvus and Milvus Lite vector storage.
- Human-agent handoff queue with a separate agent console.
- Ten-second automatic fallback to an on-duty agent.
- Same-origin public proxy configuration for Cloudflare Tunnel.

## Architecture

```mermaid
flowchart TD
    A[PDF Knowledge Base] --> B[MarkItDown Parser]
    B --> B1[PyMuPDF Text Fallback]
    B --> C[Parent-Child Chunker]
    C --> D[Semantic Parent Chunks]
    D --> E[Overlapping Child Chunks]
    E --> F[Contextual Enrichment]
    F --> G1[Dense Embeddings]
    F --> G2[BM25 Index]
    G1 --> H[Milvus]
    G2 --> I[Hybrid Retriever]
    H --> I
    I --> J[RRF Fusion]
    J --> K[Reranker]
    K --> L[Parent Context Restoration]
    L --> M[Grounded Answer Generation]
    M --> N[React UI and Citations]
```

## Retrieval Flow

1. Parse each PDF page and extract text, tables, and optional visual evidence.
2. Build semantic parent chunks with a target size of 1800 characters.
3. Split each parent into overlapping child chunks of about 350 characters.
4. Embed and index child chunks while retaining full parent text in metadata.
5. Retrieve child chunks with dense and BM25 search.
6. Fuse candidates with RRF and rerank them.
7. Keep the highest-ranked child per parent.
8. Return the complete parent text to the answer model and citation layer.

## Tech Stack

- Backend: FastAPI, Python 3.10+
- Frontend: React 19, TypeScript, Vite
- Vector store: Milvus or Milvus Lite
- Metadata storage: SQLAlchemy with SQLite, PostgreSQL, or MySQL
- Retrieval: dense embeddings, BM25, RRF, query rewrite, lexical reranking
- Parsing: MarkItDown and PyMuPDF
- Evaluation: RAGAS and custom Recall@5/MRR scripts

## Project Structure

```text
src/boeing_rag/
  api.py             FastAPI routes
  chunking.py        semantic, sliding-window, hybrid, and parent-child chunking
  retrieval.py       hybrid retrieval, RRF, reranking, parent deduplication
  vector_store.py    Milvus and BM25 integration
  parser.py          PDF parsing and PyMuPDF fallback
  ingest.py          ingestion pipeline

web/
  src/               React application
  agent.html         Human-agent console
  vite.config.ts     Vite configuration

deploy/
  public_proxy.py    Public same-origin proxy with agent endpoints blocked
  Caddyfile          Alternative reverse-proxy deployment
  docker-compose.public.yml

evals/
  data/              evaluation datasets
  ragas_eval.py      RAGAS metrics
  evaluate_recall_at_5.py
  latency_benchmark.py
```

## Quick Start

Create and activate a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[local-milvus]"
cp .env.example .env
```

Configure `.env`. For a fully local setup:

```bash
DATABASE_URL=sqlite:////absolute/path/to/data/logistics_rag.sqlite3
BOEING_RAG_MILVUS_URI=/absolute/path/to/data/logistics_milvus.db
MILVUS_COLLECTION=logistics_rag

ANSWER_API_KEY=ollama
ANSWER_BASE_URL=http://127.0.0.1:11434/v1
ANSWER_MODEL=qwen:4b

EMBEDDING_API_KEY=ollama
EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1
EMBEDDING_API_MODEL=nomic-embed-text
```

Start Ollama and pull the local models:

```bash
ollama pull qwen:4b
ollama pull nomic-embed-text
```

Initialize the database and start the API:

```bash
boeing-rag init-db
uvicorn boeing_rag.api:app --host 127.0.0.1 --port 8001
```

Start the frontend in another terminal:

```bash
cd web
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5174/
```

Human-agent console:

```text
http://127.0.0.1:5174/agent.html
```

When a customer explicitly asks for a human agent or no supported FAQ rule is
found, the customer chat creates a queued handoff request. An agent can open the
console, claim the session, exchange messages, and close the conversation.

PyCharm's built-in `63342` static server cannot compile TSX. After running
`npm run build`, opening `web/index.html` through PyCharm redirects to the built
application under `web/dist`.

## Public Access

GitHub Pages cannot host this application by itself because the RAG backend
requires a running FastAPI service, model access, and a vector store.

For a temporary public demo, run the frontend, backend, public proxy, and a
Cloudflare Tunnel:

```bash
python deploy/public_proxy.py

cloudflared tunnel \
  --url http://127.0.0.1:8088 \
  --no-autoupdate
```

The generated `https://*.trycloudflare.com` URL serves both the web application
and `/api`. The proxy blocks `/agent.html` and `/api/support/agent/*` from the
public tunnel.

For permanent deployment, use a named Cloudflare Tunnel, reverse proxy, or cloud
platform with a stable domain. Add authentication before exposing the agent
console.

The current temporary public URL is recorded in `PUBLIC_LINK.md`.

## Ingestion

Use the Upload tab in the frontend, or run:

```bash
boeing-rag ingest \
  --pdf-dir src/boeing_rag/data/uploads \
  --force --no-render-pages
```

The default chunking strategy is configured in `.env`:

```bash
CHUNK_STRATEGY=parent_child
PARENT_CHUNK_TARGET_CHARS=1800
CHILD_CHUNK_TARGET_CHARS=350
CHILD_CHUNK_OVERLAP_CHARS=80
CHILD_CHUNK_MIN_CHARS=80
```

## Evaluation

Prepare the evaluation index:

```bash
python evals/prepare_logistics_eval_index.py
```

Measure Recall@5:

```bash
python evals/evaluate_recall_at_5.py --direct --limit 100 --k 5
```

Run RAGAS:

```bash
python evals/ragas_eval.py --limit 20
```

Measure API latency:

```bash
python evals/latency_benchmark.py --limit 20 --repeats 3
```

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q src/boeing_rag tests
```

## Security

- `.env`, local databases, vector indexes, virtual environments, and Node modules
  are excluded from Git.
- `.env.example` contains placeholders only.
- Never commit API keys or production credentials.
