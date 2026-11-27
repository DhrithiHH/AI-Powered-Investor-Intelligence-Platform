
import os
from contextlib import asynccontextmanager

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize local PostgreSQL tables when the app starts."""
    create_database()
    create_tables()
    print("Local PostgreSQL initialization complete.")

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


app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)

templates = Jinja2Templates(directory="templates")


@app.get("/")
def dashboard(request: Request):
    """Render the dashboard."""
    metrics_data = get_metrics()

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
    return get_metrics()


@app.get("/health")
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    # uvicorn.run(
    #     app,
    #     host="0.0.0.0",
    #     port=8000,
    # )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
