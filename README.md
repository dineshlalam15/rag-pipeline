# RAG Pipeline — Hybrid LangGraph Document & Tabular Q&A

A modular **FastAPI** Retrieval-Augmented Generation (RAG) backend built with **LangGraph** that combines hybrid vector search across unstructured documents (`.pdf`, `.docx`, `.xml`, `.md`, `.txt`) with read-only SQLite Text-to-SQL over spreadsheets (`.csv`, `.xlsx`).

> **Privacy & Data Boundary:** Uploaded files (`./data/uploads`), SQLite databases (`./data/sqlite`), local security checks (Layers 1–3), and `CrossEncoder` reranking run locally on your machine; only text chunks, table schema summaries, and queries are sent to your configured **OpenAI** or **Google Gemini** API and **Pinecone** vector index.

---

## Tech Stack & Pipeline Overview

* **API Interface:** FastAPI + Uvicorn (REST endpoints + Swagger UI at `/docs`, Postman/`curl` ready)
* **Orchestration & Chunking:** LangGraph (`IngestionWorkflow` & `QueryWorkflow`) + LangChain text splitters (`MarkdownTextSplitter`, `RecursiveCharacterTextSplitter`)
* **LLM Runner:** OpenAI API (`gpt-4o-mini`) **or** Google Gemini via OpenAI-compatible endpoint (`gemini-3.5-flash`)
* **Embedding Model:** OpenAI `text-embedding-3-small` **or** Google `gemini-embedding-001` (`1536` MRL dimensions) + local stateless `blake2b` sparse token hashing
* **Vector Database & SQL Store:** Pinecone Hybrid Index (`dotproduct`, dense + sparse) + per-namespace SQLite (`./data/sqlite/<namespace>.db`)
* **Local Reranker:** `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, with automatic lexical fallback)
* **Caching, Guardrails & Prompts:** Redis (or built-in `memory://` TTL fallback) for 1h Query + 24h Embedding cache, PyYAML + Jinja2 templates (`prompts/*.yaml`), LLM-as-a-Judge cache gate, and 4-layer upload guardrails

### Pipeline Flow (`IngestionWorkflow` & `QueryWorkflow`)

```mermaid
flowchart TD
    Upload["POST /api/v1/upload, /ask, or CLI"] --> Guard["Validator + 4-Layer Guardrails"]
    Guard --> Store["Save locally to ./data/uploads"]
    Store --> FanOut{"LangGraph Send per file"}
    FanOut -->|"pdf, docx, xml, md, txt"| Unstruct["parser.py -> chunker.py"]
    FanOut -->|"csv, xlsx"| Tabular["tabular_parser.py -> SQLite -> 1 schema card/table"]
    Unstruct --> Embed["Dense (OpenAI/Gemini + 24h Cache) + Sparse blake2b"]
    Tabular --> Embed
    Embed --> Pinecone["Pinecone Hybrid Index"] --> Bump["Bump Redis Corpus Version"]
```

```mermaid
flowchart TD
    Q["POST /api/v1/query or /ask"] --> Cache{"Query Cache (1 hr TTL)"}
    Cache -->|"Hit"| Out["Return Cached Answer"]
    Cache -->|"Miss"| Route{"route_query (semantic / tabular / hybrid)"}
    Route -->|"semantic"| Sem["Multi-Query -> Pinecone Hybrid -> CrossEncoder"]
    Route -->|"tabular"| Sql["generate_sql -> SQLite read-only <-> fix_sql"]
    Route -->|"hybrid"| Parallel["Run Semantic & SQL in Parallel"]
    Sem & Sql & Parallel --> Synth["Synthesize Answer with [1] & [SQL-1] Citations"]
    Synth --> Judge{"LLM-as-a-Judge (>= 0.75)"}
    Judge -->|"Pass"| Save["Cache in Redis & Return"]
    Judge -->|"Fail"| ReturnNoCache["Return Without Caching"]
```

### Upload Security Guardrails (`app/ingestion/guardrails.py`)

Every upload passes a 4-layer check **before** touching disk, SQLite, or Pinecone (`400 Bad Request` on violation; skipped during `/query`):
1. **Binary & Signature Checks (local):** Blocks spoofed executables (`MZ`, `ELF`, Mach-O, `#!`), null bytes in text/CSV/XML, XML `DOCTYPE`/`ENTITY` (XXE), and validates `%PDF-` / OpenXML ZIP signatures.
2. **Malware Scan (local):** Invokes ClamAV (`clamdscan`/`clamscan`) if installed (`REQUIRE_CLAMAV=true` fails closed).
3. **Encryption, Macros & Exploits (local):** Rejects encrypted PDFs/Office docs, VBA macros/ActiveX, ZIP bombs, active PDF actions (`/JavaScript`, `/OpenAction`, `/Launch`, `/EmbeddedFile`), and CSV DDE formulas.
4. **Content & Visual Moderation:** Checks offline illegal-term patterns, then calls OpenAI `omni-moderation-latest` on text (up to 24k chars) and embedded images (`MAX_IMAGES_PER_DOCUMENT=20`). When using Gemini without `OPENAI_API_KEY`, local Layers 1–3 and illegal-term patterns stay active while remote moderation is skipped unless `MODERATION_FAIL_CLOSED=true`.

---

## Prerequisites & Hardware Specs

* **OS:** macOS, Linux, or Windows (WSL2)
* **Software:** Python **3.11+**, a **Pinecone** account (`dotproduct` index, `1536` dimensions), and an **OpenAI** or **Google AI Studio (Gemini)** API key
* **Optional Services:** Redis (`redis://localhost:6379/0`) — not required locally thanks to built-in `REDIS_URL=memory://`; ClamAV (`clamscan`) if enabling strict host AV checks
* **Hardware (for FastAPI + PyTorch `sentence-transformers` reranker):**
  * **Minimum:** **4 GB RAM**, dual-core CPU *(use `RERANKER_PROVIDER=lexical` on <4 GB machines)*
  * **Recommended:** **8 GB+ RAM** (optional CUDA or Apple MPS GPU via `RERANKER_DEVICE` for faster batch CrossEncoder scoring)

---

## Installation & Environment Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/dineshlalam15/rag-pipeline.git
cd rag-pipeline
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env` and Pinecone

```bash
cp .env.example .env
```

In the Pinecone console, create an index (default: `rag-hybrid-index`) with **`metric="dotproduct"`** and **`dimension=1536`**, then update `.env` for **either OpenAI or Gemini**:

```env
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=rag-hybrid-index
REDIS_URL=memory://

# Option A: OpenAI
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Option B: Google Gemini (leave OPENAI_API_KEY empty)
# GEMINI_API_KEY=AQ....
# LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
# LLM_MODEL=gemini-3.5-flash
# EMBEDDING_MODEL=gemini-embedding-001
# EMBEDDING_DIMENSIONS=1536
```

---

## Model Setup

LLM inference (`gpt-4o-mini` / `gemini-3.5-flash`) and dense embeddings (`text-embedding-3-small` / `gemini-embedding-001`) run via API, so only the local Hugging Face CrossEncoder weights need to be cached beforehand so the first query doesn't stall downloading them:

```bash
.venv/bin/python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

*(If working offline without Hugging Face access, set `RERANKER_PROVIDER=lexical` in `.env`.)*

---

## Usage

### Step 1: Ingest your documents

Supported formats: **`.pdf`**, **`.docx`**, **`.xml`**, **`.md`**, **`.txt`**, **`.csv`**, and **`.xlsx`**. API uploads are persisted locally under `./data/uploads/<namespace>/<document_id>/`.

* **Via CLI (single local file):**
  ```bash
  python -m app.ingestion.worker ./sample.pdf default
  python -m app.ingestion.worker ./sales.xlsx finance
  ```
* **Via HTTP Upload (`POST /api/v1/upload` or mixed `POST /api/v1/ask`):**
  ```bash
  curl -X POST http://127.0.0.1:8000/api/v1/upload \
    -F "files=@policy.pdf" \
    -F "files=@revenue.xlsx" \
    -F "namespace=finance" \
    -F "sync=true"
  ```

### Step 2: Run the server and query

```bash
uvicorn app.main:app --reload --port 8000
```

Open interactive Swagger UI at `http://127.0.0.1:8000/docs`, or query via `curl`/Postman:

* **Health check:** `GET http://127.0.0.1:8000/health`
* **Single-step Upload + Ask (`POST /api/v1/ask`):**
  ```bash
  curl -X POST http://127.0.0.1:8000/api/v1/ask \
    -F "files=@policy.pdf" \
    -F "files=@revenue.xlsx" \
    -F "namespace=finance" \
    -F "prompt=Compare total Q4 revenue in revenue.xlsx against the target cap in policy.pdf"
  ```
* **Query existing index (`POST /api/v1/query`) — supports `namespace`, `filename`/`source`, and `document_id` scoping:**
  ```json
  {
    "prompt": "Summarize the key SLA terms",
    "namespace": "default",
    "filename": "policy.pdf",
    "bypass_cache": false,
    "evaluate": true
  }
  ```

---

## Configuration & Tuning

Adjust runtime settings in **`.env`** (parsed via [settings.py](app/settings.py)) and prompt behavior in **`prompts/*.yaml`**:

* **`CHUNK_SIZE` / `CHUNK_OVERLAP`:** Characters per text chunk and overlap (defaults: `800` / `120`, read by `chunker.py`)
* **`PINECONE_TOP_K` / `RERANK_TOP_M`:** Candidate vectors fetched per expanded query vs. top passages passed after CrossEncoder reranking (defaults: `20` / `5`)
* **`MULTI_QUERY_COUNT`:** Number of search variations generated per query (default: `3`)
* **`LLM_MODEL`, `LLM_BASE_URL`, `LLM_TEMPERATURE`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`:** Active chat/embedding provider, endpoint, and vector width
* **`EVAL_CACHE_MIN_SCORE`:** Minimum Judge faithfulness & relevancy score required to cache responses (default: `0.75`)
* **`RERANKER_PROVIDER` / `RERANKER_DEVICE`:** Switch between `sentence-transformers` and `lexical`, or pin `cpu`/`mps`/`cuda`
* **`prompts/*.yaml`:** Edit `query_router.yaml`, `multi_query.yaml`, `sql_generate.yaml`, `sql_fix.yaml`, `rag_answer.yaml`, or `judge.yaml` directly without touching Python code

---

## Project Structure

```text
rag-pipeline/
├── app/
│   ├── main.py                      # FastAPI entrypoint, startup YAML prompt validation, latency logs
│   ├── settings.py                  # Pydantic settings (.env, OpenAI/Gemini auto-routing)
│   ├── container.py                 # Dependency wiring (cache, stores, guardrails, graphs, judge)
│   ├── prompts.py                   # PyYAML + Jinja2 SandboxedEnvironment registry
│   ├── logging_utils.py             # JSON stdout & rotating file logger
│   ├── contracts/                   # Pydantic & LangGraph schemas (api, ingestion, retrieval, eval, prompts)
│   ├── api/                         # /api/v1/upload, /api/v1/query, /api/v1/ask routes
│   ├── ingestion/                   # validator, guardrails, storage, parser, tabular_parser, sqlite_store, chunker, embedder, graph, worker
│   ├── retrieval/                   # LangGraph QueryWorkflow, pipeline, multi_query, vector_store, reranker
│   ├── generation/                  # PromptAssembler & OpenAI/Gemini LLMClient
│   ├── cache/                       # RedisCacheLayer + InMemoryTTLCache fallback
│   └── evaluation/                  # LLM-as-a-Judge (Faithfulness & Relevancy)
├── prompts/                         # Per-prompt *.yaml Jinja2 templates
├── data/                            # Runtime local storage (gitignored)
│   ├── uploads/<ns>/<doc_id>/       # Stored raw uploaded documents
│   └── sqlite/<ns>.db               # Per-namespace SQLite tables from CSV/XLSX
├── tests/                           # Pytest suite
├── .env.example                     # Environment template
├── requirements.txt                 # Python dependencies
└── pyproject.toml                   # Project & pytest metadata
```

---

## Troubleshooting

* **Out of memory (OOM) or slow CPU reranking:** Set `RERANKER_PROVIDER=lexical` in `.env` to bypass PyTorch/CrossEncoder memory usage, or set `RERANKER_DEVICE=cpu`.
* **First query hangs or fails downloading CrossEncoder:** Pre-cache `cross-encoder/ms-marco-MiniLM-L-6-v2` using the command in **Model Setup** or switch to `RERANKER_PROVIDER=lexical`.
* **Redis connection refused locally:** Change `REDIS_URL` in `.env` to `REDIS_URL=memory://` (uses the built-in in-memory TTL cache with no Redis server needed).
* **Port `8000` already in use:** Start Uvicorn on another port (`uvicorn app.main:app --reload --port 8001`).
* **Pinecone query errors or bad matches:** Confirm the Pinecone index uses **`metric="dotproduct"`** and matches **`1536` dimensions** (`EMBEDDING_DIMENSIONS=1536` for Gemini). Re-ingest files if switching between OpenAI and Gemini embeddings.
* **Gemini moderation or model errors (`404`/`503`):** Keep `MODERATION_FAIL_CLOSED=false` when using Gemini without `OPENAI_API_KEY`; use active Gemini IDs such as `gemini-3.5-flash` and `gemini-embedding-001`.
* **Stale cached answers:** New ingestions bump the namespace corpus version automatically; to force fresh retrieval on a single call, send `"bypass_cache": true` to `/api/v1/query`.

---

## License

Intended for distribution under the **MIT License** (add a `LICENSE` file before public redistribution; no `LICENSE` file is currently present in the repository).
