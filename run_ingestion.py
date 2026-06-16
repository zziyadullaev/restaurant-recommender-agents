"""Run ingestion to seed the vector database."""
from src.rag.ingestion import run_ingestion
from src.config import Settings

if __name__ == "__main__":
    settings = Settings()
    run_ingestion(settings)
