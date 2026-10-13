# AI-Powered Investor Intelligence Platform

A local AI-powered financial analysis application that combines structured financial metrics, annual-report retrieval, and retrieval-augmented generation (RAG) to answer investor questions.

## Features

- Annual report ingestion and processing
- Financial KPI extraction and PostgreSQL storage
- Semantic search over annual-report passages using ChromaDB
- Local text embeddings with Sentence Transformers
- RAG-based financial question answering using OpenRouter
- FastAPI backend and interactive API documentation
- Company- and year-specific financial queries
- Automated tests for ingestion, retrieval, and API behavior

## Technology Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI, Uvicorn |
| Language | Python |
| Structured storage | PostgreSQL |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Language model API | OpenRouter |
| Document processing | PyMuPDF4LLM |
| Testing | pytest |

## Prerequisites

- Python installed and available through the Windows `py` or `python` command
- PostgreSQL installed and running
- An OpenRouter API key
- The project repository and its existing application files

Use the Python version associated with the project's existing virtual environment.

## Local Setup — Windows

### 1. Open the project directory

```cmd
cd /d D:\AI-Powered-Investor-Intelligence-Platform
```

### 2. Activate the virtual environment

```cmd
.venv\Scripts\activate
```

If the virtual environment does not exist, create one with a compatible Python installation before installing dependencies.

### 3. Install dependencies

```cmd
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root. Configure the following variables using values appropriate for your local environment:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=your_openrouter_model
OPENROUTER_TIMEOUT_SECONDS=your_timeout_value
OPENROUTER_MAX_OUTPUT_TOKENS=your_token_limit

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DATABASE=investor_intelligence
POSTGRES_USER=your_postgres_user
POSTGRES_PASSWORD=your_postgres_password
POSTGRES_SSLMODE=prefer
```

The values above are examples, not verified defaults for every installation. Keep your actual working values in `.env`. Do not commit API keys or database passwords.

### 5. Start PostgreSQL

Ensure the PostgreSQL Windows service is running and that the configured database and user exist.

The application initializes its database tables during FastAPI startup.

### 6. Start the API

```cmd
python app.py
```

The application is configured for local access at `127.0.0.1:8000`.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check |
| `GET /api/metrics` | Retrieve stored financial metrics |
| `POST /api/chat` | Ask a financial question |
| `POST /api/upload` | Upload and process a financial report |
| `GET /docs` | Interactive Swagger API documentation |
| `GET /openapi.json` | OpenAPI schema |

Open Swagger in your browser:

http://127.0.0.1:8000/docs

## Data Storage

- **PostgreSQL:** Stores structured financial metrics.
- **ChromaDB:** Stores annual-report passages and their metadata in the persistent `data/chroma_db` directory.
- **Source documents:** Financial reports are stored under `data/raw_pdfs`.
- **Processed documents:** Markdown output is stored under `data/markdown`.

Keep the database and vector-store directories intact if you want to preserve previously ingested data.

## Running Tests

With the virtual environment activated, run:

```cmd
python -m pytest -v
```

## Security Notes

- Keep `.env` and its secrets out of source control.
- The API is configured for local development and does not currently provide authentication.
- Do not expose the development server publicly without implementing appropriate authentication, authorization, and deployment security controls.
- Back up PostgreSQL data and the persistent ChromaDB directory before performing destructive maintenance.

## Current Scope

This repository is configured for local PostgreSQL, ChromaDB, local embeddings, and OpenRouter-based language-model access. Azure deployment instructions and Azure service configuration are not part of the active local application setup.