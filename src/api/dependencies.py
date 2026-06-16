"""FastAPI dependency injection for the Restaurant Recommender API.

Provides shared instances of Settings, RetrievalPipeline, and RestaurantAgent
via FastAPI's Depends mechanism.
"""

from functools import lru_cache

from src.config import Settings
from src.rag.pipeline import RetrievalPipeline
from src.agent.react_agent import RestaurantAgent, create_restaurant_agent


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings instance.

    Returns:
        The application Settings loaded from environment variables.
    """
    return Settings()


@lru_cache()
def get_pipeline() -> RetrievalPipeline:
    """Get cached RetrievalPipeline instance.

    Returns:
        A RetrievalPipeline connected to the Chroma vector store.
    """
    settings = get_settings()
    return RetrievalPipeline(settings)


@lru_cache()
def get_agent() -> RestaurantAgent:
    """Get cached RestaurantAgent instance with all tools wired.

    Returns:
        A fully configured RestaurantAgent ready to process queries.
    """
    settings = get_settings()
    return create_restaurant_agent(settings)
