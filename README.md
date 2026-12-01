# RAG Pipeline (LangGraph + Hybrid RAG + Tabular SQL)

Standalone local **FastAPI** Retrieval-Augmented Generation (RAG) backend built around two **LangGraph** `StateGraph` workflows:

1. **`IngestionWorkflow`** — Validates mixed multi-file uploads (`pdf`, `docx`, `xml`, `md`, `txt`, `csv`, `xlsx`) and fans out parallel per-file branches via `Send`: unstructured documents chunk via `RecursiveCharacterTextSplitter` / `MarkdownTextSplitter` into **Pinecone**, while spreadsheets load into temporary per-namespace **SQLite** tables alongside compact `tabular_schema` summary cards in Pinecone.
2. **`QueryWorkflow`** — Checks **Query Cache (1 hr)** first, routes questions dynamically via `Command` across **Pinecone Hybrid Search** (`MultiQueryRetriever` → parallel dense + sparse queries → local `sentence-transformers` `CrossEncoderReranker`), **SQLite Text-to-SQL** (strict read-only `SELECT`/`WITH` with bounded `fix_sql` error recovery), or **both subgraphs in parallel**, synthesizes cited `[1]` + `[SQL-1]` answers, and gates caching with **LLM-as-a-Judge**.

---

## Architecture Flow

### 1. Mixed-Format Ingestion (`IngestionWorkflow`)

```mermaid
flowchart TD
    Upload["POST /api/v1/upload or /api/v1/ask"] --> Validate["File Validator + Security Guardrails (Malware, Encryption, Macros, Moderation)"]
    Validate --> LocalStore["Save to ./data/uploads"]
    LocalStore --> Dispatch{"LangGraph Send per file"}

    Dispatch -->|"pdf, docx, xml, md, txt"| TextParse["Unstructured Parser (pypdf, zipfile/ET, XML)"]
    TextParse --> Chunk["RecursiveCharacterTextSplitter / MarkdownTextSplitter"]
    Chunk --> EmbedText["OpenAI Dense (24h Embed Cache) + Sparse blake2b"]
    EmbedText --> Pinecone["Pinecone Hybrid Index"]

    Dispatch -->|"csv, xlsx"| TabularParse["Tabular Parser (csv, openpyxl multi-sheet, types)"]
    TabularParse --> SQLite["Per-Namespace SQLite (./data/sqlite/<ns>.db)"]
    SQLite --> SchemaCards["Build tabular_schema Summary Cards"]
    SchemaCards --> EmbedSchema["OpenAI Dense + Sparse"]
    EmbedSchema --> Pinecone

    Pinecone --> Finalize["finalize_batch: Bump Corpus Version"]
```

### 2. Query Routing, Parallel Retrieval & Judge Gate (`QueryWorkflow`)

```mermaid
flowchart TD
    Query["POST /api/v1/query or /api/v1/ask"] --> QCache{"check_query_cache (1 hr TTL)"}
    QCache -->|"Hit"| ReturnHit["Return Cached Answer"]
    QCache -->|"Miss (LangGraph Command)"| Router{"route_query (Skip LLM if no SQLite tables)"}

    Router -->|"semantic"| SemanticSub["semantic_rag Subgraph: multi_query -> Send(hybrid_search + metadata filter) -> CrossEncoder"]
    Router -->|"tabular"| SQLSub["tabular_sql Subgraph: generate_sql -> query_readonly <-> fix_sql (scoped by source/doc)"]
    Router -->|"hybrid (parallel)"| Both["Run semantic_rag & tabular_sql in Parallel"]

    SemanticSub --> Synth["synthesize_answer ([1] chunks + [SQL-1] SQL rows)"]
    SQLSub --> Synth
    Both --> Synth

    Synth --> Judge{"judge_and_cache (RAGAS Faithfulness & Relevancy)"}
    Judge -->|"Both >= 0.75"| SaveCache["Save to Query Cache & Return"]
    Judge -->|"Below 0.75"| SkipCache["Skip Cache, Log & Return"]
```

---

## Project Structure

```text
rag-pipeline/
├── app/
│   ├── main.py                        # FastAPI entrypoint, lifespan, JSON request latency middleware
│   ├── settings.py                      # Typed Pydantic settings (.env)
│   ├── container.py                   # ServiceContainer wiring cache, stores, guardrails, workflows, judge
│   ├── logging_utils.py               # Structured JSON stdout & rotating file logger
│   ├── prompts.py                     # YAML + Jinja2 prompt registry (prompts/*.yaml)
│   ├── contracts/                     # Centralized Pydantic schemas (api, ingestion, retrieval, eval, prompts)
│   ├── api/
│   │   ├── routes_upload.py           # POST /api/v1/upload (sync or background mixed-file batch)
│   │   └── routes_query.py            # POST /api/v1/query & POST /api/v1/ask
│   ├── ingestion/
│   │   ├── validator.py               # Size, extension & MIME checks + text/tabular router
│   │   ├── guardrails.py              # Pre-parsing malware, encryption, macro, ZIP-bomb & moderation checks
│   │   ├── storage.py                 # Safe local disk storage (./data/uploads)
│   │   ├── parser.py                  # Unstructured parsers (.pdf, .docx, .xml, .md, .txt)
│   │   ├── tabular_parser.py          # Tabular parsers (.csv, multi-sheet .xlsx) + type inference
│   │   ├── sqlite_store.py            # Per-namespace SQLite tables, schema cards & read-only SQL
│   │   ├── chunker.py                 # RecursiveCharacterTextSplitter & MarkdownTextSplitter
│   │   ├── embedder.py                # OpenAI dense embeddings (24h cache) + blake2b sparse vectors
│   │   ├── graph.py                   # LangGraph IngestionWorkflow (Send fan-out + RetryPolicy)
│   │   └── worker.py                  # Single-file & CLI entrypoint delegating to IngestionWorkflow
│   ├── retrieval/
│   │   ├── graph.py                   # LangGraph QueryWorkflow (Command, RetryPolicy, parallel subgraphs)
│   │   ├── pipeline.py                # RAGPipeline facade over QueryWorkflow
│   │   ├── multi_query.py             # LLM query expansion
│   │   ├── vector_store.py            # Pinecone hybrid dense+sparse upsert & query
│   │   └── reranker.py                # Local sentence-transformers CrossEncoder (+ lexical fallback)
│   ├── generation/
│   │   ├── prompt_assembler.py        # Grounded prompt builder combining [1] chunks & [SQL-1] rows
│   │   └── llm_client.py              # OpenAI Chat Completions wrapper
│   ├── cache/
│   │   ├── in_memory_cache.py         # Local TTL fallback cache
│   │   └── redis_cache.py             # Versioned Query Cache (1h) & Embedding Cache (24h)
│   └── evaluation/
│       └── judge.py                   # LLM-as-a-Judge (Faithfulness & Relevancy)
├── tests/                             # Pytest suite (validation, parsers, SQLite, graphs, API)
├── prompts/                           # Per-prompt YAML + Jinja2 templates
├── .env.example
├── requirements.txt
└── pyproject.toml
```

---

## Quickstart (Local Machine)

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Fill in PINECONE_API_KEY and either OPENAI_API_KEY or GEMINI_API_KEY
# For Gemini: LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/, LLM_MODEL=gemini-3.5-flash, EMBEDDING_MODEL=gemini-embedding-001, EMBEDDING_DIMENSIONS=1536
# Use REDIS_URL=memory:// (no local Redis server required) or redis://localhost:6379/0
# RERANKER_PROVIDER=sentence-transformers (default model: cross-encoder/ms-marco-MiniLM-L-6-v2)
# ENABLE_UPLOAD_GUARDRAILS=true & ENABLE_CONTENT_MODERATION=true (omni-moderation-latest for text + embedded images)
# PROMPTS_DIR=prompts (directory of per-prompt *.yaml Jinja2 templates)
```

### Upload Security Guardrails (`app/ingestion/guardrails.py`)

Every upload passes through a four-layer inspection gate (`UploadGuardrails.inspect_upload()`) **before** any file is written to `./data/uploads`, loaded into SQLite, or embedded into Pinecone (returns `400 Bad Request` on violation; never runs during `/query`):

1. **Layer 1 — Binary & Signature Checks (100% local):** Blocks spoofed executables (`MZ`, `ELF`, Mach-O, `#!` scripts), null bytes in text/CSV/XML, XML `DOCTYPE`/`ENTITY` (XXE), and verifies expected magic bytes (`%PDF-`, `PK\x03\x04`).
2. **Layer 2 — Malware Scan (100% local):** Automatically runs ClamAV (`clamdscan`/`clamscan`) if installed on the host (`REQUIRE_CLAMAV=true` fails closed when absent).
3. **Layer 3 — Encryption, Macros & Exploits (100% local):** Blocks password-protected PDFs (`/Encrypt` / `is_encrypted`), encrypted OLE2/ZIP Office files, VBA macros/ActiveX (`vbaProject.bin`, `activeX/`), ZIP bombs (entry, size, and ratio limits), active PDF actions (`/JavaScript`, `/OpenAction`, `/Launch`, `/EmbeddedFile`), and CSV DDE formula injection (`=cmd|`, `=HYPERLINK(...)`).
4. **Layer 4 — Content & Visual Safety Moderation:** Runs offline illegal-term pattern matching first, then calls OpenAI's dedicated **`omni-moderation-latest`** classifier (`client.moderations.create` — free, non-chat endpoint) across extracted text (up to 24k chars) and embedded PDF/DOCX/XLSX images (`MAX_IMAGES_PER_DOCUMENT=20`) to catch illegal text and NSFW/nudity photos. Toggleable via `ENABLE_CONTENT_MODERATION` and `MODERATION_FAIL_CLOSED`.

### 3. Run the FastAPI Server

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. Optional: Ingest a Single Local File via CLI

```bash
python -m app.ingestion.worker ./sample.pdf default
python -m app.ingestion.worker ./sales.xlsx default
```

### 5. Run Tests

```bash
.venv/bin/pytest -v
```

---

## API Endpoints (Postman Ready — No UI Required)

| Method | Path | Body Type | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | Service health check |
| `POST` | `/api/v1/upload` | `form-data` | Upload 1 or multiple mixed files (`file` or `files`); set `sync=true` to return `parser_flow`, `tables_loaded`, `rows_loaded`, and `chunks_upserted` immediately |
| `POST` | `/api/v1/query` | `raw JSON` | Send `{"prompt": "..."}` (or `{"query": "..."}`), optionally scoped by `namespace`, `source`/`filename`, or `document_id`; checks 1h Query Cache unless `bypass_cache=true`, runs `QueryWorkflow` + `LLMAsAJudge` |
| `POST` | `/api/v1/ask` | `form-data` | Single-step route: attach mixed `files` (e.g., `.pdf` + `.xlsx`) + `prompt` (with optional `namespace`, `source`/`filename`, `document_id`), ingests synchronously via `IngestionWorkflow`, and answers via `QueryWorkflow` |

### Testing Mixed PDF + Excel & Single-File Filtering in Postman

1. **Combined Mixed Upload + Question (`POST http://127.0.0.1:8000/api/v1/ask`)**
   - Body → **form-data**:
     - `files` (Type: **File**) → attach both `policy.pdf` and `revenue.xlsx`
     - `prompt` (Type: **Text**) → `"Compare total Q4 revenue in the spreadsheet against the target cap in the PDF"`
     - `namespace` (Type: **Text**, optional) → e.g. `finance` (defaults to `default`)
   - Response returns `uploaded_documents` (showing `parser_flow: "text"` vs. `"tabular"` and `tables_loaded`), `route_used` (`"semantic"`, `"tabular"`, or `"hybrid"`), `sql_queries`, `citations`, and `evaluation`.
2. **Follow-Up Query Across All Files in a Namespace (`POST http://127.0.0.1:8000/api/v1/query`)**
   - Body → **raw → JSON**:
     ```json
     {
       "prompt": "What is the total revenue by quarter?",
       "namespace": "finance",
       "bypass_cache": false,
       "evaluate": true
     }
     ```
3. **Single-File Filtering Inside a Shared Namespace (`POST http://127.0.0.1:8000/api/v1/query`)**
   - Scoping parameters:
     - **`namespace`** isolates groups of documents (defaults to `"default"`).
     - **`source` (or alias `filename`)** scopes retrieval and SQLite tables to a filename inside a shared namespace without needing an internal UUID.
     - **`document_id`** (returned in `/upload` and `/ask` responses) targets one exact uploaded version when duplicate filenames exist.
   - Example querying only `policy.pdf` inside `"default"` (Cache keys isolate per file filter automatically):
     ```json
     {
       "prompt": "Summarize the key SLA terms",
       "namespace": "default",
       "filename": "policy.pdf"
     }
     ```
