"""LangSmith tracing configuration for observability.

Sets up environment variables and provides a LangSmith client
for monitoring chain executions, tool calls, and LLM interactions.
"""

import os

from langsmith import Client

from src.config import Settings


def configure_tracing(settings: Settings) -> None:
    """Configure LangSmith tracing via environment variables.

    Sets the required environment variables for LangChain's built-in
    LangSmith integration to capture traces automatically.

    Args:
        settings: Application settings with LangSmith configuration.
    """
    os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langchain_tracing_v2).lower()
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project


def get_langsmith_client(settings: Settings) -> Client:
    """Create and return a LangSmith client for evaluation and monitoring.

    Args:
        settings: Application settings with LangSmith API key.

    Returns:
        A configured LangSmith Client instance.
    """
    return Client(api_key=settings.langchain_api_key)
