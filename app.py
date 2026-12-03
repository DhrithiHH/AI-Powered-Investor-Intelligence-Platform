
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

from ingestion.ingest_documents import parse_company_year
from routes.ingestion import list_uploaded_files, router as ingestion_router
from routes.chat import router as chat_router
from utils.cloudinary_storage import list_pdfs
from utils.file_analysis import load_analysis_for_cloudinary_files

load_dotenv()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    print("Application startup complete (Cloudinary + file-based analysis mode).")
    yield
    print("Application shutdown complete.")


app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    lifespan=lifespan,
)

app.include_router(
    ingestion_router,
    prefix="/api",
    tags=["Ingestion"],
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"],
)

# Mount static files only if the directory exists
if Path("static").exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")


@app.api_route("/", methods=["GET", "HEAD"])
def dashboard(request: Request):
    """Render the dashboard (supports GET and HEAD for Render health checks)."""
    if request.method == "HEAD":
        from fastapi.responses import Response
        return Response(status_code=200)

    try:
        available_files = list_uploaded_files().get("files", [])
    except Exception:
        available_files = []

    available_companies: dict[str, dict] = {}
    for file_info in available_files:
        company_name, year_str = parse_company_year(Path(file_info["name"]))
        if company_name:
            key = company_name.lower()
            if key not in available_companies:
                available_companies[key] = {
                    "company": company_name,
                    "year": year_str,
                }

    available_company_list = sorted(
        available_companies.values(),
        key=lambda item: item["company"].lower(),
    )

    try:
        metrics_data = load_analysis_for_cloudinary_files(available_files)
    except Exception:
        metrics_data = []

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics_data,
            "available_files": available_files,
            "available_company_list": available_company_list,
            "total_companies": len(available_companies),
            "total_reports": len(available_files),
        },
    )


@app.get("/api/metrics")
def metrics():
    try:
        return load_analysis_for_cloudinary_files(list_pdfs())
    except Exception:
        return []


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
