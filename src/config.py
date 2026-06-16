"""Centralized configuration using Pydantic Settings for environment variable management."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    Required variables (startup fails if missing):
        - ANTHROPIC_API_KEY
        - LANGCHAIN_API_KEY
    """

    # LLM Configuration (Anthropic/Claude)
    anthropic_api_key: str
    anthropic_model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.7

    # Vector DB Configuration
    chroma_persist_directory: str = "./chroma_db"
    embedding_model: str = "all-MiniLM-L6-v2"

    # LangSmith Configuration
    langchain_tracing_v2: bool = True
    langchain_api_key: str
    langchain_project: str = "restaurant-recommender"

    # Application Configuration
    max_query_length: int = 500
    max_results: int = 10
    fallback_message: str = (
        "I'm unable to process that request. "
        "Please try rephrasing your restaurant query."
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )
