
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

from database.metrics import get_metrics
from database.postgres_sql import create_database
from database.create_table import create_tables
from routes.ingestion import router as ingestion_router
from routes.chat import router as chat_router

load_dotenv()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize PostgreSQL tables when the app starts."""
    try:
        create_database()
        create_tables()
        print("PostgreSQL initialization complete.")
    except Exception as exc:
        logger.warning(f"Database initialization failed (app will still start): {exc}")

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
        metrics_data = get_metrics()
    except Exception:
        metrics_data = []

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics_data,
            "total_companies": len(metrics_data),
            "total_reports": len(metrics_data),
        },
    )


@app.get("/api/metrics")
def metrics():
    try:
        return get_metrics()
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
