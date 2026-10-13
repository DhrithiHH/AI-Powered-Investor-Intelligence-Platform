# AI-Powered Investor Intelligence Platform

A local-first financial document intelligence system built with FastAPI, PostgreSQL, ChromaDB, and OpenRouter. It ingests company annual-report PDFs, converts them to Markdown, stores semantically searchable passages in a persistent local vector store, deterministically extracts structured financial KPIs from labelled tables, and answers company- and year-scoped financial questions using Retrieval-Augmented Generation (RAG).

> **Scope disclaimer.** This is a local-development and research tool. It does not provide investment advice, automated trading, guaranteed financial-data accuracy, or institutional-grade analytics.

---

## Table of Contents

1. [Problem Statement and Solution](#1-problem-statement-and-solution)
2. [Feature Matrix](#2-feature-matrix)
3. [Technology Stack](#3-technology-stack)
4. [System Architecture](#4-system-architecture)
5. [Document Ingestion Flow](#5-document-ingestion-flow)
6. [Question Answering and RAG Flow](#6-question-answering-and-rag-flow)
7. [Financial KPI Extraction](#7-financial-kpi-extraction)
8. [Database and Persistence Design](#8-database-and-persistence-design)
9. [API Reference](#9-api-reference)
10. [Repository Structure](#10-repository-structure)
11. [Prerequisites and Setup](#11-prerequisites-and-setup)
12. [Running the Application](#12-running-the-application)
13. [Example API Usage](#13-example-api-usage)
14. [Error Handling and Edge Cases](#14-error-handling-and-edge-cases)
15. [Testing Strategy](#15-testing-strategy)
16. [Design Decisions and Trade-offs](#16-design-decisions-and-trade-offs)
17. [Limitations and Production-Readiness Gaps](#17-limitations-and-production-readiness-gaps)
18. [Security and Data Handling](#18-security-and-data-handling)
19. [Future Roadmap](#19-future-roadmap)
20. [Engineering Case Study](#20-engineering-case-study)
21. [Developer](#developer)

---

## 1. Problem Statement and Solution

### The Problem

Annual reports are dense, multi-hundred-page PDF documents containing both structured financial statements (income statements, balance sheets, cash-flow statements) and unstructured narrative disclosures (risk factors, growth strategies, management commentary). Locating a specific reported figure, comparing metrics across fiscal years, or identifying risk themes requires manually navigating these documents — a time-consuming and error-prone process.

### The Solution

This platform automates the extraction and retrieval pipeline:

| Step | What happens | Automation level |
|---|---|---|
| **Document intake** | PDF upload via API or dashboard UI | Fully automated |
| **Text extraction** | PDF → Markdown conversion preserving table structure | Fully automated |
| **Semantic indexing** | Markdown chunked and embedded into a persistent vector store | Fully automated |
| **KPI extraction** | Six financial metrics parsed deterministically from Markdown tables | Automated; accuracy depends on table layout |
| **Narrative extraction** | Risk factors and growth drivers extracted via LLM structured output | Automated; depends on LLM provider availability |
| **Structured persistence** | Extracted metrics stored in PostgreSQL | Automated |
| **Question answering** | Natural language questions answered using stored metrics + retrieved report passages | Automated; answer quality depends on retrieval relevance and LLM behavior |

### What remains manual or dependent on external factors

- **Document quality:** Extraction accuracy depends on PDF rendering, table formatting, and PyMuPDF4LLM's Markdown conversion fidelity.
- **Company/year identification:** Derived from the uploaded filename convention, not from verified report metadata.
- **LLM behavior:** Narrative extraction and chat answers depend on the selected OpenRouter model's capabilities and availability.
- **Financial correctness:** Parsing success does not constitute independent financial verification.

---

## 2. Feature Matrix

| Feature | Actual Behavior | Implementation Evidence | Status |
|---|---|---|---|
| PDF upload | Accepts multipart `file` field; validates `.pdf` extension (case-insensitive) | `routes/ingestion.py` | **Implemented and tested** |
| Local PDF retention | Saves to `data/raw_pdfs/` with sanitized filename; rejects duplicate names | `routes/ingestion.py` | **Implemented and tested** |
| PDF → Markdown conversion | PyMuPDF4LLM converts to `data/markdown/{stem}.md` | `ingestion/pdf_to_markdown.py` | **Implemented** |
| Text chunking | Recursive character splitter: 1,800 chars, 250 overlap, Markdown-aware separators, duplicate removal | `ingestion/semantic_chunker.py` | **Implemented** |
| Local embeddings | `sentence-transformers/all-MiniLM-L6-v2` on CPU via LangChain HuggingFace adapter | `ingestion/semantic_chunker.py` | **Implemented** |
| Vector persistence | ChromaDB PersistentClient at `data/chroma_db/`, collection `investor_reports`, cosine similarity | `vectorstore/chroma_store.py` | **Implemented** |
| Semantic retrieval | Company/year metadata filtering, candidate over-fetching (10×), duplicate removal | `vectorstore/chroma_store.py` | **Implemented and mock-tested** |
| Financial KPI extraction | Deterministic Markdown table parsing for 6 numeric fields; Amazon FY2024 dedicated extractor | `rag/kpi_extractor_rag.py` | **Implemented and tested** |
| Narrative field extraction | OpenRouter structured JSON output for risk factors and growth drivers | `rag/kpi_extractor_rag.py`, `llm/openrouter_client.py` | **Implemented** |
| Metric persistence | INSERT with `ON CONFLICT (company, year) DO UPDATE` upsert to PostgreSQL `financial_metrics` table, backed by a matching UNIQUE constraint | `database/save_metrics.py`, `database/create_table.py` | **Implemented; PostgreSQL integration script verified against PostgreSQL 18** |
| Grounded chat | Combines PostgreSQL metrics + ChromaDB passages in OpenRouter prompt | `routes/chat.py` | **Implemented and mock-tested** |
| Web dashboard | Jinja2 server-rendered dashboard with upload UI, chat interface, and metrics display | `app.py`, `templates/dashboard.html`, `static/style.css` | **Implemented** |
| Duplicate upload protection | HTTP 409 when filename already exists in `data/raw_pdfs/` | `routes/ingestion.py` | **Implemented and tested** |
| Failed upload cleanup | Removes newly saved PDF on ingestion failure | `routes/ingestion.py` | **Implemented and tested** |
| Authentication | No authentication or authorization code present | All route files | **Not implemented** |

---

## 3. Technology Stack

| Technology | Role in Active Code | Version | Status |
|---|---|---|---|
| **Python** | Backend language | No version pinned; developed with 3.13.x | Active |
| **FastAPI** | HTTP API framework, request validation, OpenAPI docs, static/template serving | `0.136.3` | Active |
| **Uvicorn** | ASGI development server | `0.35.0` | Active |
| **Pydantic** | Request/response validation, structured LLM output schemas | `2.11.7` | Active |
| **PostgreSQL** | Relational storage for extracted financial metrics | External dependency | Active |
| **SQLAlchemy** | Database engine creation and raw SQL execution | `2.0.50` | Active |
| **psycopg2-binary** | PostgreSQL driver | `2.9.10` | Active |
| **ChromaDB** | Persistent local vector store for document chunks | Imported; not pinned in `requirements.txt` | Active |
| **HuggingFace Embeddings** | Local embedding model (`all-MiniLM-L6-v2`) via `langchain-huggingface` | Not pinned in `requirements.txt` | Active |
| **LangChain Core** | `Document` type and `RecursiveCharacterTextSplitter` | `1.4.0` | Active |
| **PyMuPDF4LLM** | PDF-to-Markdown conversion | `1.27.2.3` | Active |
| **OpenAI SDK** | OpenAI-compatible client for OpenRouter API calls | `2.41.0` | Active |
| **Jinja2** | Server-side HTML template rendering for dashboard | `3.1.6` | Active |
| **python-dotenv** | Environment variable loading from `.env` | `1.1.1` | Active |
| **python-multipart** | Multipart form data parsing for file uploads | `0.0.32` | Active |
| **pytest** | Test runner | Present in venv; not in `requirements.txt` | Active (dev) |
| **langchain-openai** | Listed in `requirements.txt` | `1.2.2` | **Installed but not actively imported** |
| **langchain-experimental** | Listed in `requirements.txt` | `0.4.2` | **Installed but not actively imported** |
| **React** | `package.json` declares React dependencies | `^18.3.0` | **Present but not active** — no React source or build is served |

> **Note:** `requirements.txt` does not list `chromadb`, `langchain-huggingface`, `langchain-text-splitters`, or `sentence-transformers`, which are active runtime imports. The existing virtual environment includes them as transitive dependencies. A clean install from `requirements.txt` alone may require manual additions.

---

## 4. System Architecture

The active application entry point is `app.py`. A separate `main.py` exists but defines an independent minimal FastAPI application that is not imported or launched by `app.py`; its routes are not part of the active API.

```mermaid
flowchart TB
    subgraph Client["Client Layer"]
        Browser["Browser / Dashboard"]
        APICaller["API Client (curl, etc.)"]
    end

    subgraph API["FastAPI Application — app.py"]
        Root["GET / — Dashboard"]
        Health["GET /health"]
        Metrics["GET /api/metrics"]
        Upload["POST /api/upload"]
        Chat["POST /api/chat"]
    end

    subgraph Ingestion["Document Ingestion Pipeline"]
        PDFStore["Local PDF Storage\ndata/raw_pdfs/"]
        Converter["PDF → Markdown\nPyMuPDF4LLM"]
        MDStore["Markdown Storage\ndata/markdown/"]
        Chunker["Recursive Character Splitter\n1,800 chars / 250 overlap"]
        Embedder["Local Embeddings\nall-MiniLM-L6-v2"]
        KPI["KPI Extractor\nDeterministic + LLM Narrative"]
    end

    subgraph Storage["Persistence Layer"]
        Chroma["ChromaDB\ndata/chroma_db/\ncollection: investor_reports"]
        Postgres["PostgreSQL\ntable: financial_metrics"]
    end

    subgraph External["External Services"]
        OpenRouter["OpenRouter API\nLLM Provider"]
    end

    Browser --> Root
    Browser --> Upload
    Browser --> Chat
    APICaller --> Upload
    APICaller --> Chat
    APICaller --> Metrics
    APICaller --> Health

    Upload --> PDFStore
    Upload --> Converter
    Converter --> MDStore
    MDStore --> Chunker
    Chunker --> Embedder
    Embedder --> Chroma
    Upload --> KPI
    KPI -- "table parsing" --> MDStore
    KPI -- "narrative evidence" --> Chroma
    KPI -- "structured output" --> OpenRouter
    KPI -- "save metrics" --> Postgres

    Chat -- "company list + stored metrics" --> Postgres
    Chat -- "semantic query" --> Chroma
    Chat -- "prompt + completion" --> OpenRouter

    Root -- "metrics display" --> Postgres
    Metrics --> Postgres
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `app.py` | Application entry point; lifespan handler creates database and tables on startup; mounts routes, static files, and templates |
| `routes/ingestion.py` | PDF upload endpoint with validation, file persistence, and ingestion orchestration |
| `routes/chat.py` | Question-answering endpoint with company/year resolution, dual-source evidence retrieval, and LLM prompt construction |
| `ingestion/pdf_to_markdown.py` | PDF → Markdown conversion using PyMuPDF4LLM |
| `ingestion/semantic_chunker.py` | Markdown splitting into overlapping chunks; local embedding model initialization |
| `ingestion/ingest_documents.py` | Orchestrates the full ingestion pipeline: convert → chunk → embed → store → extract KPIs → save metrics |
| `vectorstore/chroma_store.py` | ChromaDB wrapper with persistent storage, chunk upload with source replacement, and filtered retrieval with deduplication |
| `rag/kpi_extractor_rag.py` | Deterministic financial metric extraction from Markdown tables; LLM-based narrative field extraction; evidence collection from local files and vector store |
| `llm/openrouter_client.py` | OpenRouter API client with JSON mode support, fallback handling, Pydantic validation, and error management |
| `database/postgres_sql.py` | PostgreSQL connection management, database creation |
| `database/create_table.py` | DDL for `financial_metrics` table |
| `database/save_metrics.py` | Metric persistence with upsert logic |
| `database/metrics.py` | Dashboard metrics query (latest per company/year) |
| `templates/dashboard.html` | Full-featured dashboard with upload UI, chat interface, and financial metrics display |

There is no message queue, background worker, scheduler, caching layer, authentication middleware, or active Azure service in the code path.

---

## 5. Document Ingestion Flow

### Step-by-Step Lifecycle

1. **Client uploads a PDF** via `POST /api/upload` (multipart form-data, field name `file`).
2. **Filename validation:** The route checks that a filename exists and that the extension is `.pdf` (case-insensitive).
3. **Path sanitization:** Client-supplied directory components are stripped using `Path(file.filename).name`.
4. **Duplicate check:** If a file with the same sanitized name already exists in `data/raw_pdfs/`, the request is rejected with HTTP 409.
5. **File persistence:** The uploaded bytes are written to `data/raw_pdfs/{safe_filename}`.
6. **PDF conversion:** `PDFToMarkdownConverter` uses PyMuPDF4LLM to produce `data/markdown/{stem}.md`.
7. **Company/year parsing:** The filename is parsed for company name and year (e.g., `2024_Tesla.pdf` → company=`Tesla`, year=`2024`).
8. **Chunking:** `RecursiveCharacterTextSplitter` splits the Markdown into overlapping documents (1,800 char chunks, 250 char overlap). Duplicate chunks (by normalized content) are removed.
9. **Embedding and vector storage:** Each chunk is embedded using the local `all-MiniLM-L6-v2` model. ChromaDB deletes any existing chunks for the same `source_file`, then adds the new documents with metadata (`company`, `year`, `source_file`, `chunk_index`).
10. **KPI extraction:** The extractor reads the corresponding Markdown file and parses six financial metrics from labelled tables. It then collects narrative evidence from local Markdown sections and ChromaDB, and requests risk factors and growth drivers from OpenRouter as structured JSON.
11. **Metric persistence:** Extracted metrics are saved to PostgreSQL's `financial_metrics` table.
12. **Response:** The API returns the filename and a success message.

### Sequence Diagram

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI Upload Route
    participant F as data/raw_pdfs
    participant P as PyMuPDF4LLM
    participant M as data/markdown
    participant S as Semantic Chunker
    participant E as Embedding Model
    participant V as ChromaDB
    participant K as KPI Extractor
    participant L as OpenRouter
    participant D as PostgreSQL

    C->>A: POST /api/upload (multipart PDF)
    A->>A: Validate filename and .pdf extension
    A->>A: Sanitize filename (strip directory components)
    A->>A: Check for duplicate filename

    alt Duplicate exists
        A-->>C: 409 "A file with this name already exists"
    end

    A->>F: Write PDF to data/raw_pdfs/
    A->>P: Convert PDF to Markdown
    P->>M: Write .md to data/markdown/
    A->>S: Chunk Markdown (1800 chars, 250 overlap)
    S->>S: Remove duplicate chunks
    A->>E: Generate embeddings for each chunk
    A->>V: Delete existing source_file chunks
    A->>V: Add new chunks with metadata and embeddings

    A->>K: Extract financial KPIs
    K->>M: Parse Markdown tables (deterministic)
    K->>M: Collect narrative evidence sections
    K->>V: Retrieve risk/growth passages
    opt Narrative evidence available
        K->>L: Request structured risk factors and growth drivers
        L-->>K: JSON response (or error)
    end

    K->>D: Save metrics to financial_metrics table
    A-->>C: 200 {"message": "...", "file_name": "..."}

    alt Ingestion exception
        A->>F: Delete newly saved PDF (cleanup)
        A-->>C: 500 "Document ingestion failed due to an internal server error."
    end
```

### Failure and Consistency Behavior

| Scenario | Behavior | Evidence |
|---|---|---|
| Ingestion exception | Route deletes the newly saved raw PDF; returns generic HTTP 500 | `routes/ingestion.py` L69–93; tested in `test_ingestion.py` |
| Markdown generated before failure | Markdown file is **not** cleaned up | No cleanup code for `data/markdown/` |
| ChromaDB chunks written before failure | Chunks are **not** rolled back | No compensating delete after partial ingestion |
| Vector + database writes | Separate operations; **not atomic** | `ingest_documents.py` steps 3–5 are sequential, independent |
| Duplicate detection | Filename-based, not content-based | `routes/ingestion.py` L36–40 |

---

## 6. Question Answering and RAG Flow

### Request Processing

1. **Input validation:** The `ChatRequest` Pydantic model requires `question` (min length 1). `company` and `year` are optional.
2. **Company resolution:** The route queries PostgreSQL for all distinct company names. If `company` is not provided, it performs case-insensitive word-boundary matching against the question text. If multiple companies match, the question is treated as ambiguous and the user is asked to specify.
3. **Year resolution:** If `year` is not provided, the first four-digit year (1900–2099) found in the question text is used.
4. **Structured metric lookup:** The route queries PostgreSQL for the latest `financial_metrics` record matching the resolved company and year.
5. **Semantic retrieval:** The route embeds the question using the local model and queries ChromaDB with company/year metadata filters for up to 5 unique passages.
6. **Evidence evaluation:** If neither metrics nor passages exist, a no-data message is returned without calling the LLM.
7. **Prompt construction:** Structured metrics and retrieved passages are placed in clearly separated prompt sections. The prompt instructs the LLM to treat PostgreSQL as authoritative for structured data and to avoid fabricating figures.
8. **LLM completion:** OpenRouter is called with temperature 0.1 using the configured model (default: `liquid/lfm-2.5-2.6b:free`).
9. **Response:** The answer, resolved company, year, and retrieval flags (`metrics_found`, `report_passages_found`) are returned.

### Sequence Diagram

```mermaid
sequenceDiagram
    participant C as Client / Dashboard
    participant A as FastAPI Chat Route
    participant D as PostgreSQL
    participant E as Embedding Model
    participant V as ChromaDB
    participant L as OpenRouter

    C->>A: POST /api/chat {question, company?, year?}
    A->>A: Validate and strip question
    A->>D: SELECT DISTINCT company FROM financial_metrics
    A->>A: Resolve company (explicit or word-boundary match)
    A->>A: Resolve year (explicit or regex extraction)

    alt Company not resolved
        A-->>C: 200 {"answer": "Please specify one company..."}
    else Company resolved
        A->>D: SELECT latest metrics for company + year
        A->>E: Embed question
        A->>V: Query with company/year filters (top_k=5)
        V-->>A: Up to 5 unique passages

        alt No metrics AND no passages
            A-->>C: 200 {"answer": "No stored metrics or relevant report passages found..."}
        else Evidence exists
            A->>A: Construct prompt with separated evidence sections
            A->>L: Chat completion (temperature=0.1)
            L-->>A: Generated answer
            A-->>C: 200 {answer, company, year, metrics_found, report_passages_found}
        end
    end

    alt Rate limit error
        A-->>C: 503 "The chat model is temporarily unavailable..."
    end

    alt Other exception
        A-->>C: 500 "Chat request failed due to an internal server error."
    end
```

### Grounding Safeguards and Their Limitations

| Safeguard | What it does | What it does not guarantee |
|---|---|---|
| Dual-source prompt separation | PostgreSQL metrics and ChromaDB passages are labelled distinctly in the prompt | The LLM may still conflate or ignore the separation |
| PostgreSQL declared authoritative | Prompt instructs LLM to use database values for structured facts | No enforcement mechanism exists beyond prompt instructions |
| Temperature 0.1 | Reduces response randomness | Does not eliminate hallucinations |
| No-data short circuit | Skips LLM call when both stores return empty results | If one source has irrelevant data, the LLM is still called |
| Metadata-filtered retrieval | Chroma queries filter by company and year | Exact string matching; case differences between stores can cause missed results |

The response does not include citations, source page numbers, retrieval distances, or raw evidence passages.

---

## 7. Financial KPI Extraction

### Extraction Architecture

The KPI extraction system uses a **hybrid approach**: deterministic parsing for numeric financial fields and LLM-based extraction for narrative fields.

### Numeric Fields — Deterministic Table Parsing

| Metric | Recognized Labels | Source Constraint |
|---|---|---|
| Revenue | `revenue`, `total revenue`, `total revenues`, `net sales`, `total net sales` | Excludes segment/geographic sections |
| Net Income | `net income`, `net earnings` | Excludes segment/geographic sections |
| Operating Income | `operating income`, `income from operations` | Excludes segment/geographic sections |
| Cash Flow from Operating Activities | `cash from operating activities`, `operating cash flow`, `net cash provided by operating activities` | Any section |
| Total Assets | `total assets` | Balance sheet sections only |
| Total Liabilities | `total liabilities` | Balance sheet sections only |

**How the generic extractor works** (`extract_financial_metrics_from_markdown`):

1. Locates the corresponding Markdown file in `data/markdown/` by matching company name and year in the filename.
2. Tracks Markdown headings to identify section context (operations, cash flow, balance sheet, or excluded segments).
3. Identifies table header rows containing year labels to determine which column corresponds to the requested fiscal year.
4. Matches row labels against known aliases for each metric.
5. Applies priority scoring: consolidated statement sections are preferred over summary tables.
6. **Year-safety guard:** When a table header exists but does not contain the requested year, that table's rows are skipped entirely — preventing extraction of a wrong-year value.
7. Numeric normalization: strips commas, currency symbols (`$`, `€`, `£`), HTML tags, and Markdown bold markers. Converts parenthesized values to negative numbers. Values like `—`, `-`, or `n/a` return `None`.

**Amazon FY2024 dedicated extractor** (`extract_amazon_2024_metrics`):

A specialized function handles Amazon's specific consolidated statement layout, including:
- Section detection by heading text (operations, cash flows, balance sheets).
- Year-column identification from row-level year labels.
- Total Liabilities computed by summing four recognized liability components (`total current liabilities`, `long-term lease liabilities`, `long-term debt`, `other long-term liabilities`) — only when all four are present.

### Narrative Fields — LLM-Based Extraction

| Field | Method |
|---|---|
| Top Risk Factors | Structured LLM output from report evidence |
| Top Growth Drivers | Structured LLM output from report evidence |

**Evidence collection for narrative extraction:**

1. **Local Markdown evidence:** Searches the report file for income statement, cash flow, balance sheet, risk factor, and growth strategy sections using heading patterns. Skips table-of-contents entries using heuristics (short passages, `....` dotted lines).
2. **ChromaDB vector evidence:** Retrieves up to 2 passages each for risk factors and growth drivers using semantic queries filtered by company and year.
3. **Context construction:** Evidence is deduplicated, prioritized (local risk → vector risk → local growth → vector growth), and truncated to 5,000 characters.
4. **LLM request:** `get_structured_completion` sends the evidence to OpenRouter with JSON mode enabled, requesting a `NarrativeMetrics` Pydantic model (lists of strings for each field).
5. **Graceful degradation:** If the LLM call fails, deterministic numeric results are preserved and narrative lists remain empty.

### Test-Verified Extraction Behavior

| Test | What it validates |
|---|---|
| `test_amazon_2024_official_report_financial_metrics` | All 6 numeric fields against expected Amazon FY2024 values from the local Markdown fixture |
| `test_generic_extractor_does_not_use_wrong_year` | Returns `None` when the table contains years 2022/2023 but year 2024 is requested |
| `test_generic_extractor_supports_unseen_company` | Correctly extracts from a synthetic report for an arbitrary company |
| `test_generic_extractor_handles_negative_and_missing_values` | Parses `1,000` → `1000`, `(125)` → `-125`, `—` → `None` |
| `test_generic_extractor_does_not_reuse_year_header_between_tables` | Resets year-column tracking across separate tables within the same section |

> **Important distinction:** Test fixtures validate parsing logic against specific Markdown layouts. They do not validate extraction accuracy across all company report formats, currencies, table structures, or original PDF renderings.

---

## 8. Database and Persistence Design

### PostgreSQL

**Initialization:** On application startup, `app.py`'s lifespan handler calls:
1. `create_database()` — connects to the PostgreSQL `postgres` maintenance database and creates the configured application database if it doesn't exist.
2. `create_tables()` — executes `CREATE TABLE IF NOT EXISTS` DDL.

**Schema:**

```mermaid
erDiagram
    FINANCIAL_METRICS {
        SERIAL id PK
        VARCHAR_100 company
        VARCHAR_10 year
        TEXT revenue
        TEXT net_income
        TEXT operating_income
        TEXT cash_flow
        TEXT total_assets
        TEXT total_liabilities
        TEXT risk_factors
        TEXT growth_drivers
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }
```

| Design Choice | Rationale | Trade-off |
|---|---|---|
| Financial fields are `TEXT`, not `NUMERIC` | Preserves original report formatting and units without conversion | Prevents SQL-level numeric aggregation or comparison |
| `year` is `VARCHAR(10)`, not `INTEGER` | Accommodates non-numeric fiscal-year labels | Requires explicit casting for numeric comparison |
| Single table, no foreign keys | Simplicity for a single-entity model | No referential integrity for companies or reports |
| `created_at` default | Tracks record creation time | No update timestamp |

<a name="schema-consistency-note"></a>

### Schema Consistency and Upsert Behavior

`database/create_table.py` defines the named constraint `uq_financial_metrics_company_year`, enforcing uniqueness on `(company, year)`. This supports the conflict target used by `database/save_metrics.py`:

`ON CONFLICT (company, year) DO UPDATE`

The initialization code handles two scenarios:

- **Fresh database:** The table is created with the UNIQUE constraint.
- **Existing table:** A PostgreSQL `DO $$` block checks `pg_constraint` and adds the constraint if it is missing.

The existing-table upgrade path assumes that no duplicate `(company, year)` pairs prevent constraint creation. If duplicates exist, PostgreSQL rejects the constraint addition. The application does not automatically delete, merge, or select between duplicate financial records; these must be resolved deliberately before the constraint can be added.

Six database-schema tests use an in-memory SQLite database to exercise uniqueness and upsert behavior. In addition, `tests/test_postgres_schema_integration.py` has been run manually against PostgreSQL 18 using the isolated `investor_intelligence_test` database. It verified the actual `create_tables()` migration, the composite UNIQUE constraint, duplicate rejection, and successful repeated execution. The PostgreSQL integration script is not part of the 27-test pytest suite and must be run separately.

### ChromaDB Vector Store

| Property | Value | Source |
|---|---|---|
| Storage path | `data/chroma_db/` | `vectorstore/chroma_store.py` L24 |
| Client type | `PersistentClient` | `vectorstore/chroma_store.py` L27 |
| Collection name | `investor_reports` | `vectorstore/chroma_store.py` L31 |
| Distance metric | Cosine (`hnsw:space: cosine`) | `vectorstore/chroma_store.py` L33 |
| Chunk metadata | `company`, `year`, `source_file`, `chunk_index` | `vectorstore/chroma_store.py` L65–72 |
| Chunk IDs | SHA-256 of `{source_file}:{index}:{content}` | `vectorstore/chroma_store.py` L59–61 |
| Re-ingestion | Deletes all chunks with matching `source_file` before adding new ones | `vectorstore/chroma_store.py` L82–84 |

### File System Persistence

| Resource | Location | Persisted across restarts |
|---|---|---|
| Raw uploaded PDFs | `data/raw_pdfs/` | Yes (local filesystem) |
| Converted Markdown | `data/markdown/` | Yes (local filesystem) |
| ChromaDB data | `data/chroma_db/` | Yes (PersistentClient) |

All paths are relative to the process working directory.

---

## 9. API Reference

Active routes are registered in `app.py`. No route declares authentication or authorization.

### GET /

**Purpose:** Renders the Jinja2 dashboard with financial metrics data.

| Property | Value |
|---|---|
| Template | `templates/dashboard.html` |
| Data source | `database.metrics.get_metrics()` — latest record per company/year |
| Response | HTML page |

### GET /health

**Purpose:** Static health check endpoint.

```json
{"status": "healthy"}
```

This does not verify PostgreSQL, ChromaDB, embedding model, or OpenRouter connectivity.

### GET /api/metrics

**Purpose:** Returns the latest financial metrics record for each company/year pair.

**Response:** JSON array of metric objects, ordered by company.

```json
[
  {
    "id": 1,
    "company": "Tesla",
    "year": "2024",
    "revenue": "97690",
    "net_income": "7153",
    "operating_income": "7076",
    "cash_flow": "14923",
    "total_assets": "122070",
    "total_liabilities": "48390",
    "risk_factors": "Production delays...",
    "growth_drivers": "Energy generation...",
    "created_at": "2024-01-15T10:30:00",
    "rn": 1
  }
]
```

> **Note:** The response includes the window function column `rn` from the deduplication query.

### POST /api/upload

**Purpose:** Upload and ingest a PDF annual report.

**Content-Type:** `multipart/form-data`

**Request:** Form field `file` (required) — a PDF file.

**Success response (200):**

```json
{
  "message": "Document uploaded and ingested successfully.",
  "file_name": "2024_Tesla.pdf"
}
```

| Status | Condition |
|---|---|
| **200** | File accepted and full ingestion pipeline completed |
| **400** | Missing filename or non-`.pdf` extension |
| **409** | A file with the same sanitized name already exists |
| **500** | Ingestion exception; newly saved PDF is cleaned up; generic error message returned |

**Validations performed:**
- Filename exists and ends in `.pdf` (case-insensitive)
- Path traversal protection via `Path(file.filename).name`
- Duplicate filename rejection

**Validations not performed:**
- PDF magic bytes / content type verification
- Upload size limit
- Content scanning or malware detection
- Issuer/year validation against document content

### POST /api/chat

**Purpose:** Answer financial questions using stored metrics and report passages.

**Content-Type:** `application/json`

**Request body:**

```json
{
  "question": "What were Tesla's revenue and net income in 2024?",
  "company": "Tesla",
  "year": 2024
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | `string` | Yes | Pydantic `min_length=1`; whitespace-only rejected by route |
| `company` | `string \| null` | No | If omitted, inferred from question text |
| `year` | `integer \| null` | No | If omitted, extracted from question (first 4-digit year 1900–2099) |

**Success response with evidence (200):**

```json
{
  "answer": "Based on the stored financial data, Tesla's revenue in 2024 was...",
  "company": "Tesla",
  "year": 2024,
  "metrics_found": true,
  "report_passages_found": 3
}
```

**Informational responses (200):**
- Company not resolved: `{"answer": "Please specify one company..."}`
- No data found: `{"answer": "No stored metrics or relevant report passages were found for..."}`

| Status | Condition |
|---|---|
| **200** | Answer, company-resolution request, or no-data message |
| **400** | Question is whitespace-only after stripping |
| **422** | Standard FastAPI/Pydantic validation failure (missing field, wrong type) |
| **503** | OpenRouter rate-limit error |
| **500** | Other exception (database, vector store, embedding, or provider failure) |

**Interactive documentation:** Available at `http://127.0.0.1:8000/docs` (Swagger UI) and `http://127.0.0.1:8000/redoc` when the application is running.

---

## 10. Repository Structure

```
.
├── app.py                          # Active FastAPI application entry point
├── main.py                         # Separate inactive FastAPI app (not used by app.py)
├── requirements.txt                # Python dependencies (partial — see §3 note)
├── package.json                    # React dependency manifest (not active)
├── project_journey.md              # Development phase journal
├── config/
│   └── settings.yaml               # Frontend URL; commented-out Azure config
├── routes/
│   ├── ingestion.py                # POST /api/upload endpoint
│   ├── chat.py                     # POST /api/chat endpoint
│   ├── dashboard.py                # GET /api/metrics (used by main.py, not app.py)
│   └── health.py                   # GET /health (used by main.py, not app.py)
├── ingestion/
│   ├── ingest_documents.py         # Ingestion pipeline orchestrator
│   ├── pdf_to_markdown.py          # PDF → Markdown converter
│   └── semantic_chunker.py         # Text splitter and embedding model factory
├── rag/
│   ├── kpi_extractor_rag.py        # Financial KPI extraction (deterministic + LLM)
│   ├── inspect_tesla_chunks.py     # Diagnostic script
│   └── retrieval_debug.py          # Diagnostic script
├── vectorstore/
│   └── chroma_store.py             # ChromaDB persistent wrapper and retriever
├── llm/
│   └── openrouter_client.py        # OpenRouter API client with structured output
├── database/
│   ├── postgres_sql.py             # Connection management, database creation
│   ├── create_table.py             # DDL for financial_metrics table
│   ├── save_metrics.py             # Metric persistence with upsert
│   └── metrics.py                  # Dashboard metrics query
├── templates/
│   └── dashboard.html              # Jinja2 dashboard (upload, chat, metrics display)
├── static/
│   └── style.css                   # Dashboard stylesheet
├── tests/
│   ├── test_ingestion.py           # Upload route and KPI extraction tests
│   ├── test_database_schema.py     # Database schema and upsert tests
│   ├── test_postgres_schema_integration.py
│   ├── test_chat.py                # Chat route tests
│   └── test_vectorstore.py         # Retriever filter tests
├── data/                           # Runtime data (gitignored where appropriate)
│   ├── raw_pdfs/                   # Uploaded PDF files
│   ├── markdown/                   # Converted Markdown files
│   └── chroma_db/                  # ChromaDB persistence (gitignored)
├── extract_tesla_risk_factors.py   # Standalone: extract Item 1A from Tesla 10-K
├── ingest_tesla_risk_factors.py    # Standalone: ingest extracted risk factors
└── archive/                        # Empty directory
```

> Excluded from tree: `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.git/`, `data/chroma_db/` contents, and other generated artifacts.

---

## 11. Prerequisites and Setup

### Required Software

| Dependency | Purpose | Notes |
|---|---|---|
| **Python 3.10+** | Runtime | No minimum version is pinned; type hints use `X \| None` syntax (3.10+) |
| **PostgreSQL** | Financial metrics storage | Must allow connecting to `postgres` maintenance database for auto-creation |
| **OpenRouter API key** | LLM calls for chat and narrative extraction | Required for full functionality |
| **Internet access** | First-run embedding model download | `sentence-transformers/all-MiniLM-L6-v2` is downloaded and cached by HuggingFace on first use |

### Environment Configuration

Create a `.env` file in the project root (**never commit this file**):

```dotenv
# Required PostgreSQL settings
POSTGRES_DATABASE=investor_intelligence
POSTGRES_USER=your_postgres_user
POSTGRES_PASSWORD=your_postgres_password

# Optional PostgreSQL settings (defaults shown)
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_SSLMODE=disable

# Required for chat and narrative extraction
OPENROUTER_API_KEY=your_openrouter_api_key

# Optional OpenRouter settings (defaults shown)
OPENROUTER_MODEL=liquid/lfm-2.5-2.6b:free
OPENROUTER_TIMEOUT_SECONDS=45
OPENROUTER_MAX_OUTPUT_TOKENS=1200
```

| Variable | Required | Default | Used By |
|---|---|---|---|
| `POSTGRES_DATABASE` | Yes | — | `database/postgres_sql.py` |
| `POSTGRES_USER` | Yes | — | `database/postgres_sql.py` |
| `POSTGRES_PASSWORD` | Yes | — | `database/postgres_sql.py` |
| `POSTGRES_HOST` | No | `localhost` | `database/postgres_sql.py` |
| `POSTGRES_PORT` | No | `5432` | `database/postgres_sql.py` |
| `POSTGRES_SSLMODE` | No | `disable` | `database/postgres_sql.py` |
| `OPENROUTER_API_KEY` | Yes* | — | `llm/openrouter_client.py` |
| `OPENROUTER_MODEL` | No | `liquid/lfm-2.5-2.6b:free` | `llm/openrouter_client.py`, `routes/chat.py` |
| `OPENROUTER_TIMEOUT_SECONDS` | No | `45` | `llm/openrouter_client.py` |
| `OPENROUTER_MAX_OUTPUT_TOKENS` | No | `1200` | `llm/openrouter_client.py` |

\* Required for chat and KPI narrative extraction. Upload and deterministic KPI extraction work without it but narrative fields will fail.

### Dependency Installation Note

`requirements.txt` does not explicitly list all active runtime imports. The following packages are imported in source code but not pinned in `requirements.txt`:

- `chromadb`
- `langchain-huggingface`
- `langchain-text-splitters`
- `sentence-transformers`

These may be installed as transitive dependencies of other listed packages. If a clean install from `requirements.txt` alone fails, install them manually:

```cmd
pip install chromadb langchain-huggingface langchain-text-splitters sentence-transformers
```

---

## 12. Running the Application

### Windows

```cmd
cd /d D:\AI-Powered-Investor-Intelligence-Platform
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

### Linux / macOS

```bash
cd AI-Powered-Investor-Intelligence-Platform
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The server binds to `127.0.0.1:8000`.

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8000/` | Web dashboard (upload, chat, metrics) |
| `http://127.0.0.1:8000/docs` | Swagger UI interactive API documentation |
| `http://127.0.0.1:8000/redoc` | ReDoc API documentation |
| `http://127.0.0.1:8000/openapi.json` | OpenAPI schema |

### Filename Convention for Uploads

The ingestion pipeline parses company name and year from the uploaded filename:

| Filename Pattern | Parsed Company | Parsed Year |
|---|---|---|
| `2024_Tesla.pdf` | `Tesla` | `2024` |
| `2024_AnnualReport_Apple.pdf` | `Apple` | `2024` |
| `Microsoft_2024.pdf` | `Microsoft` | `2024` |

---

## 13. Example API Usage

### Upload a Document

```cmd
curl -X POST "http://127.0.0.1:8000/api/upload" ^
  -F "file=@C:\reports\2024_Tesla.pdf;type=application/pdf"
```

**Response:**

```json
{
  "message": "Document uploaded and ingested successfully.",
  "file_name": "2024_Tesla.pdf"
}
```

### Ask a Financial Question

```cmd
curl -X POST "http://127.0.0.1:8000/api/chat" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"What were Tesla's revenue and net income in 2024?\", \"company\": \"Tesla\", \"year\": 2024}"
```

**Response:**

```json
{
  "answer": "Based on the stored financial data for Tesla in 2024...",
  "company": "Tesla",
  "year": 2024,
  "metrics_found": true,
  "report_passages_found": 5
}
```

### Retrieve Stored Metrics

```cmd
curl "http://127.0.0.1:8000/api/metrics"
```

**Response:**

```json
[
  {
    "id": 1,
    "company": "Tesla",
    "year": "2024",
    "revenue": "97690",
    "net_income": "7153",
    "operating_income": "7076",
    "cash_flow": "14923",
    "total_assets": "122070",
    "total_liabilities": "48390",
    "risk_factors": "Production delays and component constraints\n...",
    "growth_drivers": "Energy generation and storage\n...",
    "created_at": "2024-01-15T10:30:00",
    "rn": 1
  }
]
```

---

## 14. Error Handling and Edge Cases

| Scenario | Behavior | Status Code | Evidence |
|---|---|---|---|
| Non-PDF upload | Rejected with "Only PDF files are supported." | 400 | Tested: `test_upload_rejects_non_pdf` |
| Missing filename | Rejected with "No filename provided." | 400 | `routes/ingestion.py` L18–22 |
| Duplicate filename | Rejected with "A file with this name already exists." | 409 | Tested: `test_upload_does_not_overwrite_existing_file` |
| Empty/whitespace question | Rejected with "Question cannot be empty." | 400 | Tested: `test_chat_rejects_empty_question` |
| Ambiguous company (multiple matches) | Asks user to specify one company | 200 | Tested: `test_identify_company_avoids_ambiguous_questions` |
| No company identifiable | Asks user to specify a company | 200 | Tested: `test_chat_requires_company_when_not_identifiable` |
| No metrics and no passages | Returns "No stored metrics or relevant report passages found..." | 200 | Tested: `test_chat_returns_graceful_message_when_no_data_exists` |
| Metrics exist but no passages | LLM is still called with metrics-only context | 200 | Tested: `test_chat_uses_metrics_when_no_report_passages_exist` |
| OpenRouter rate limit | "The chat model is temporarily unavailable..." | 503 | `routes/chat.py` L231–239 |
| OpenRouter general failure | "Chat request failed due to an internal server error." | 500 | Tested: `test_chat_handles_openrouter_failure` |
| Ingestion failure | PDF cleanup attempted; generic error returned | 500 | Tested: `test_upload_returns_500_when_ingestion_fails` |
| Ingestion failure — file cleanup | Newly saved PDF is deleted; confirmed non-existence | 500 | Tested: `test_upload_removes_new_file_when_ingestion_fails` |
| Internal error details | Exception details are logged server-side, never exposed in API responses | — | `routes/ingestion.py` L88–93, `routes/chat.py` L241–250 |

---

## 15. Testing Strategy

### Framework and Structure

| Property | Value |
|---|---|
| Framework | pytest |
| Test files | `tests/test_ingestion.py` (11 tests), `tests/test_chat.py` (9 tests), `tests/test_vectorstore.py` (1 test), `tests/test_database_schema.py` (6 tests) |
| Test client | FastAPI `TestClient` for route tests |
| External mocking | `unittest.mock.patch` for database, vector-store, embedding, and LLM dependencies where applicable |
| Latest verified test run | 27 passed in 18.77 seconds |

The six database-schema tests use an in-memory SQLite database. Separately, `tests/test_postgres_schema_integration.py` was executed manually against PostgreSQL 18 using the isolated `investor_intelligence_test` database. It verified the actual `create_tables()` migration, the composite UNIQUE constraint on `(company, year)`, duplicate rejection, and successful repeated execution. The PostgreSQL integration script is not included in the 27-test pytest suite and must be run separately.

### Running Tests

```cmd
python -m pytest tests/ -v
```

### Coverage by Area

| **Database schema** | UNIQUE-key behavior, inserts, upserts, preservation of existing values with `COALESCE`, and duplicate rejection | In-memory SQLite database | PostgreSQL-specific upgrade block and live PostgreSQL behavior |

| Area | What Is Tested | What Is Mocked | What Is Not Tested |
|---|---|---|---|
| **Upload route** | Extension rejection, mocked successful upload, ingestion failure handling, duplicate protection, failed-upload file cleanup | `ingest_document`, `ChromaVectorStore`, `get_embeddings` | Real PDF conversion, real embeddings, real ChromaDB, real PostgreSQL |
| **Filename parsing** | Three filename patterns (`2024_Company`, `2024_Report_Company`, `Company_2024`) | Nothing | Arbitrary filenames, non-ASCII, edge cases |
| **KPI extraction** | Amazon FY2024 fixture values, wrong-year guard, generic company extraction, negative values, missing values, table-header reset across tables | MARKDOWN_DIR (monkeypatched to tmp_path) | Real PDF → Markdown pipeline, all report formats, currencies |
| **Chat route** | Company resolution (explicit, inferred, ambiguous), no-data path, metrics-only path, OpenRouter failure | Database engine, stored metrics, vector store, LLM client | Live database, live ChromaDB, live LLM, answer quality |
| **Retriever** | Company/year filter construction, result structure | ChromaDB collection, embeddings | Real vector similarity, real persistence |

### Test Classification

| Classification | Tests |
|---|---|
| **Unit tests with mocked dependencies** | All route tests, retriever test |
| **Unit tests with filesystem fixtures** | KPI extractor tests (write synthetic Markdown to `tmp_path`) |
| Integration tests | Manual PostgreSQL schema integration script; not included in pytest |
| **End-to-end tests** | None |
| **Live provider tests** | None |

---

## 16. Design Decisions and Trade-offs

### Deterministic KPIs Over Full-LLM Extraction

**Chosen:** Parse six financial metrics directly from Markdown tables using regex and section tracking. Use LLM only for narrative fields (risk factors, growth drivers).

**Why:** Deterministic parsing is reproducible, testable, and independent of LLM availability or behavior. Financial figures in standardized tables can be reliably extracted with pattern matching when the table layout is known.

**Trade-off:** The extractor depends on specific Markdown table layouts produced by PyMuPDF4LLM. Unconventional table formats, image-based tables, or different PDF renderers may produce Markdown that the parser cannot handle. The Amazon FY2024 special-case function demonstrates this fragility.

**Alternative:** Full LLM-based extraction would handle diverse formats more flexibly but would introduce non-determinism, LLM dependency for every upload, and difficulty in testing exact values.

### Dual-Store Architecture (PostgreSQL + ChromaDB)

**Chosen:** Store structured financial metrics in PostgreSQL and unstructured document chunks in ChromaDB.

**Why:** Structured metrics benefit from exact queries, relational operations, and persistence guarantees. Unstructured passages benefit from semantic similarity search. Keeping them separate allows each store to be optimized for its use case.

**Trade-off:** No shared transaction boundary. A failure between vector storage and metric persistence can leave the system in an inconsistent state. The chat endpoint must query both stores independently.

### Company/Year From Filename

**Chosen:** Parse company name and fiscal year from the uploaded PDF filename rather than extracting them from document content.

**Why:** Simple, fast, and deterministic. Avoids the complexity of reliable document metadata extraction from heterogeneous PDF structures.

**Trade-off:** Entirely dependent on user naming convention. No validation against actual report content. Typos or misattributed filenames propagate into stored metrics and vector metadata.

### OpenRouter as LLM Provider

**Chosen:** Use OpenRouter's OpenAI-compatible API with a free-tier default model.

**Why:** Eliminates the need for local GPU resources or a paid API subscription for development. The OpenAI SDK compatibility simplifies integration.

**Trade-off:** Dependent on external service availability and rate limits. Free-tier models may have quality limitations. No local fallback exists.

### Generic Error Responses

**Chosen:** Upload and chat endpoints return generic error messages; exception details are logged server-side only.

**Why:** Prevents leaking internal implementation details, file paths, database errors, or provider responses to API clients.

**Trade-off:** Makes client-side debugging harder. No structured error codes or correlation IDs for troubleshooting.

---

## 17. Limitations and Production-Readiness Gaps

| Area | Current State | Classification |
|---|---|---|
| **PostgreSQL upgrade-path verification** | The UNIQUE constraint is defined in the DDL, and an idempotent PostgreSQL block handles existing tables. The upgrade block has not been verified by an automated PostgreSQL integration test. Existing duplicates can prevent constraint creation. | Remaining verification gap |
| **PDF parsing robustness** | Extraction accuracy depends on PyMuPDF4LLM's Markdown rendering of each specific PDF | Verified current limitation |
| **Table extraction fragility** | One company (Amazon) has a dedicated extractor; others rely on generic heading/alias matching | Verified current limitation |
| **No unit/currency tracking** | Extracted financial values are stored as text without units, currency, or scale metadata | Verified current limitation |
| **No source provenance** | Extracted values do not track source page, table identifier, or extraction confidence | Verified current limitation |
| **Company/year validation** | Derived from filename only; no verification against document content | Verified current limitation |
| **Partial failure persistence** | Markdown files and ChromaDB chunks are not cleaned up if a later ingestion step fails | Verified current limitation |
| **No authentication** | All endpoints are publicly accessible; no API keys, sessions, or RBAC | Verified current limitation |
| **No upload size limit** | No application-level constraint on uploaded file size | Verified current limitation |
| **No content-type verification** | Only filename extension is checked; PDF magic bytes are not validated | Verified current limitation |
| **No CORS configuration** | No CORS middleware is configured | Verified current limitation |
| **Retrieval without citations** | Chat responses do not include source passages, page numbers, or retrieval distances | Verified current limitation |
| **Case sensitivity across stores** | PostgreSQL company lookup is case-insensitive; ChromaDB metadata filters use exact string matching | Potential risk requiring further verification |
| **Health endpoint** | Returns static `{"status": "healthy"}` without checking database or vector store connectivity | Verified current limitation |
| **LLM hallucination risk** | Prompt grounding reduces but cannot eliminate unsupported or fabricated answers | Verified current limitation |
| **No structured logging** | Uses `print()` statements; no structured log format, log levels, or correlation IDs | Verified current limitation |
| **Incomplete `requirements.txt`** | Active imports `chromadb`, `langchain-huggingface`, `langchain-text-splitters` are not explicitly listed | Verified current limitation |
| **No CI/CD pipeline** | `.github/workflows/` directory exists but is empty | Verified current limitation |
| **No Docker configuration** | No Dockerfile or docker-compose.yml present | Verified current limitation |

---

## 18. Security and Data Handling

### Implemented Controls

| Control | Implementation | Evidence |
|---|---|---|
| Filename sanitization | `Path(file.filename).name` strips directory traversal components | `routes/ingestion.py` L33 |
| Duplicate file protection | Pre-existing filenames are rejected before any write | `routes/ingestion.py` L36–40 |
| Extension validation | Only `.pdf` suffix accepted (case-insensitive) | `routes/ingestion.py` L24–28 |
| Generic error responses | Internal exceptions are not exposed in API responses | `routes/ingestion.py` L88–93, `routes/chat.py` L241–250 |
| Credential isolation | Secrets loaded from `.env`; `.env` is gitignored | `.gitignore` L23–24, `database/postgres_sql.py` |
| Database identifier safety | `psycopg2.sql.Identifier` used for database name in DDL | `database/postgres_sql.py` L62, L86–88 |
| LLM output validation | OpenRouter responses are JSON-parsed and Pydantic-validated; all-null results are rejected | `llm/openrouter_client.py` L254–283 |

### Current Security Limitations

| Area | Current State |
|---|---|
| Authentication / Authorization | Not implemented; all endpoints are publicly accessible |
| Rate limiting | Not implemented |
| Upload size limits | Not enforced at application level |
| PDF content validation | No magic byte verification, malware scanning, or content inspection |
| CORS | Not configured |
| HTTPS | Not configured; relies on reverse proxy or deployment infrastructure |
| Audit logging | Not implemented |
| Data encryption | No application-level encryption for stored PDFs, Markdown, or database contents |
| Server log exposure | `print()` statements may output sensitive operational details; logs should not be publicly accessible |

---

## 19. Future Roadmap

All entries below are **proposed future work**, not completed features.

### Tier 1 — Reliability

- Add PostgreSQL integration tests using a disposable database to verify fresh schema initialization, existing-table upgrades, and upsert behavior.
- Implement ingestion state tracking with cleanup for partial failures across Markdown, ChromaDB, and PostgreSQL
- Add idempotent re-ingestion that safely replaces all derived data for a given source document

### Tier 2 — Financial Data Accuracy

- Store extraction provenance: source page, table identifier, units, currency, and extraction confidence
- Replace company-specific extractor special cases with a more generalizable table-parsing strategy
- Add numeric type columns alongside text fields for SQL-level aggregation and comparison

### Tier 3 — Retrieval Quality

- Add source citations and retrieval distances to chat responses
- Normalize company name aliases across PostgreSQL and ChromaDB
- Implement retrieval evaluation metrics (e.g., precision@k against labelled query sets)

### Tier 4 — Security

- Add API authentication (API keys, OAuth, or session-based)
- Configure CORS middleware
- Enforce upload size limits and PDF content validation
- Add rate limiting

### Tier 5 — Observability

- Replace `print()` with structured logging (e.g., `structlog` or Python `logging` with JSON format)
- Add health checks that verify PostgreSQL and ChromaDB connectivity
- Implement request tracing with correlation IDs

### Tier 6 — Testing

- Add PostgreSQL integration tests using disposable test databases
- Add ChromaDB integration tests with temporary persistence directories
- Add end-to-end tests: upload PDF → verify metrics → ask question → validate answer
- Pin and reconcile all runtime dependencies in `requirements.txt`

### Tier 7 — Deployment

- Add Dockerfile and docker-compose configuration
- Set up CI/CD pipeline (GitHub Actions)
- Add production ASGI server configuration (gunicorn + uvicorn workers)

---

## 20. Engineering Case Study

### The Problem

Financial analysts and researchers need to extract, compare, and query financial data from company annual reports. These reports are published as PDFs with inconsistent formatting, mixing structured financial tables with unstructured narrative sections. Manually locating specific figures across multiple companies and fiscal years is slow and error-prone.

### The System Built

A local-first FastAPI application that combines three data-processing strategies:

1. **Deterministic extraction** — Financial metrics (revenue, net income, operating income, cash flow, total assets, total liabilities) are parsed directly from Markdown tables using section tracking, label matching, and fiscal-year column identification. This approach is reproducible and testable.

2. **LLM-assisted narrative extraction** — Risk factors and growth drivers are extracted using structured LLM output from OpenRouter, grounded in evidence collected from both local Markdown sections and semantically retrieved vector-store passages.

3. **RAG-based question answering** — User questions are answered by combining stored structured metrics with semantically relevant report passages in a carefully constructed prompt that separates and labels evidence sources.

### Key Technical Decisions

| Decision | Rationale |
|---|---|
| Deterministic table parsing over LLM extraction for numeric fields | Reproducibility, testability, independence from LLM availability |
| Dual-store architecture (PostgreSQL + ChromaDB) | Each store optimized for its data type; structured queries for metrics, semantic search for passages |
| Filename-based company/year identification | Simplicity and speed over complex document metadata extraction |
| Local-first design (ChromaDB PersistentClient, local PDF/Markdown storage) | No cloud dependency for core functionality; external dependency only for LLM calls |
| Source-file-based chunk replacement | Predictable re-ingestion behavior without requiring content-based deduplication |

### Engineering Challenges Visible in the Implementation

1. **Report layout diversity:** The generic Markdown table parser must handle varying heading structures, column orders, and label conventions across different companies' annual reports. The existence of a dedicated Amazon FY2024 extractor demonstrates the tension between generalization and accuracy.

2. **Year-column safety:** The extractor must avoid silently returning a wrong-year value when a table's columns don't include the requested fiscal year. This required explicit year-header tracking with reset logic between tables — a behavior validated by dedicated tests.

3. **Cross-store consistency:** The vector store and relational database are updated in separate operations. The failure-cleanup code handles the raw PDF file but does not compensate for partially written derived data.

4. **Information-hiding in error responses:** Hiding implementation details from API responses while preserving diagnostic information in server logs required careful exception handling in both upload and chat routes.

5. **Duplicate management at multiple levels:** Duplicates are handled at the upload level (filename rejection), chunking level (normalized content deduplication), vector storage level (source-file replacement), and retrieval level (normalized result deduplication).

### How Correctness Was Tested

The test suite validates route behavior, filename parsing, and extraction logic using mocked external dependencies and filesystem fixtures. Key verified behaviors include:
- Upload validation and error handling (extension, duplicate, failure cleanup)
- KPI extraction accuracy against Amazon FY2024 fixture values
- Year-safety guard preventing wrong-year extraction
- Numeric normalization (commas, parenthesized negatives, missing values)
- Chat route resolution logic and graceful degradation paths

Tests do **not** cover live database, vector store, embedding model, LLM provider, or end-to-end workflows.

### Known Limitations

- **Database schema consistency:** The mismatch between the upsert conflict target and the original table DDL was identified and corrected by adding a composite UNIQUE constraint and an existing-table upgrade path. SQLite tests cover the uniqueness and upsert behavior, while automated PostgreSQL integration testing remains future work.
- No authentication, authorization, or rate limiting
- No extraction provenance, citations, or confidence scoring
- Incomplete dependency manifest

### What Would Be Required for Production

1. Add automated PostgreSQL integration tests and consider a formal migration strategy as schema evolution becomes more complex.
2. Implement authentication, authorization, and rate limiting
3. Add upload validation (size limits, content inspection)
4. Implement ingestion state tracking with compensating cleanup
5. Add structured logging, health checks, and observability
6. Expand test coverage to include integration and end-to-end tests
7. Pin and reconcile all runtime dependencies
8. Add containerization and CI/CD pipeline
9. Deploy behind a reverse proxy with HTTPS

---

## Developer

**Dhrithi H H**

**GitHub**: [https://github.com/DhrithiHH](https://github.com/DhrithiHH)
**LinkedIn**: [dhrithi-h-h-609b08291](https://www.linkedin.com/in/dhrithi-h-h-609b08291)
