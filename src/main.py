"""FastAPI application entry point for the Restaurant Recommender."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router
from src.config import Settings
from src.observability.tracing import configure_tracing


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler — configures tracing on startup."""
    settings = Settings()
    configure_tracing(settings)
    yield


app = FastAPI(
    title="Restaurant Recommender API",
    description=(
        "AI-powered restaurant recommendation engine using RAG, "
        "LangChain agents, and Claude for intelligent suggestions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
